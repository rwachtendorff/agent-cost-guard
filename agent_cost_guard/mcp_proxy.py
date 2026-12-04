"""Zero-dependency MCP (Model Context Protocol) STDIO circuit-breaker proxy.

Wraps any stdio MCP server (e.g. Claude Desktop, Cursor, Windsurf, Cline, Hermes)
without changing a single line of server or client code. Intercepts single AND
batched JSON-RPC 2.0 messages (``tools/call`` and ``tools/list``) to enforce:

- Simultaneous in-flight ``tools/call`` capacity reservation (steps, tokens, USD, concurrency)
- Duplicate in-flight JSON-RPC ``id`` protection & overflow rejection (never silently drops active calls)
- Mandatory security scanning & accounting even on late, expired, or untracked responses
- Glob-based tool allow/deny policies & scoped ``PolicyRule``s
- Argument safety (path traversal, secret leakage) & indirect injection defense
- Multi-pattern loop, cycle, quasi-loop & tool-storm detection
- MCP tool-poisoning & mid-session rug-pull detection via SHA-256 pinning
"""

from __future__ import annotations

import json
import subprocess  # nosec B404
import sys
import threading
import time
import warnings
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Sequence, TextIO, Tuple

from .guard import (
    BudgetExceededError,
    CostSource,
    GuardError,
    PolicyViolationError,
    SessionGuard,
    StepRecord,
)
from .security import ToolCatalogVerifier

JSONRPC_GUARD_ERROR_CODE = -32000


def _extract_mcp_result_text(result: Any) -> str:
    if not isinstance(result, dict):
        return ""
    parts: List[str] = []
    content = result.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("text"), str):
                parts.append(item["text"])
            res_obj = item.get("resource")
            if isinstance(res_obj, dict) and isinstance(res_obj.get("text"), str):
                parts.append(res_obj["text"])
    elif isinstance(content, str):
        parts.append(content)
    contents = result.get("contents")
    if isinstance(contents, list):
        for item in contents:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
    messages = result.get("messages")
    if isinstance(messages, list):
        for item in messages:
            if isinstance(item, dict):
                msg_content = item.get("content")
                if isinstance(msg_content, dict) and isinstance(msg_content.get("text"), str):
                    parts.append(msg_content["text"])
                elif isinstance(msg_content, str):
                    parts.append(msg_content)
    if isinstance(result.get("structuredContent"), (dict, list)):
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    return "\n".join(parts)


def _extract_mcp_message_untrusted_text(msg: Dict[str, Any]) -> str:
    parts: List[str] = []
    res_txt = _extract_mcp_result_text(msg.get("result"))
    if res_txt:
        parts.append(res_txt)
    err = msg.get("error")
    if isinstance(err, dict):
        if isinstance(err.get("message"), str) and err["message"]:
            parts.append(err["message"])
        if err.get("data") is not None:
            parts.append(json.dumps(err["data"], ensure_ascii=False, default=str))
    return "\n".join(parts)


def _make_jsonrpc_error(req_id: Any, message: str, data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": JSONRPC_GUARD_ERROR_CODE, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


class MCPStdioProxy:
    """In-stream JSON-RPC 2.0 circuit-breaker filter for MCP stdio servers."""

    def __init__(
        self,
        guard: SessionGuard,
        model: str = "mcp-stdio",
        estimate_tokens_from_chars: bool = True,
        *,
        pending_ttl_s: float = 300.0,
        max_pending_calls: int = 1024,
        max_expired_history: int = 4096,
        inspect_tools_list: bool = True,
        reject_expired_responses: bool = False,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.guard = guard
        self.model = model
        self.estimate_tokens_from_chars = estimate_tokens_from_chars
        self.pending_ttl_s = float(pending_ttl_s)
        self.max_pending_calls = max(1, int(max_pending_calls))
        self.max_expired_history = max(64, int(max_expired_history))
        self.inspect_tools_list = inspect_tools_list
        self.reject_expired_responses = reject_expired_responses
        self._clock: Callable[[], float] = clock or time.monotonic
        self._lock = threading.Lock()
        # key -> (kind, tool_name, tool_args, in_tokens, reservation_id, pre_warning_note, created_at)
        self._pending_calls: Dict[str, Tuple[str, str, Any, int, Optional[str], str, float]] = {}
        # key -> (kind, tool_name, tool_args, in_tokens, pre_warning_note, expired_at)
        self._expired_calls: OrderedDict[str, Tuple[str, str, Any, int, str, float]] = OrderedDict()
        # Non-tool request IDs (initialize, ping, resources/list, etc.) to distinguish control messages
        self._control_ids: OrderedDict[str, float] = OrderedDict()
        self._catalog_verifier = ToolCatalogVerifier(
            score_threshold=guard.config.injection_score_threshold
        )

    def _cost_source(self) -> CostSource:
        if self.model == "mcp-stdio":
            return "unbilled"
        return "mcp_traffic_estimate"

    def _reservation_model(self) -> str:
        if self.model == "mcp-stdio":
            return "local/llama"
        return self.model

    def _estimate_tokens(self, payload: Any) -> int:
        if not self.estimate_tokens_from_chars:
            return 0
        try:
            raw = json.dumps(payload, ensure_ascii=False, default=str)
        except TypeError:
            raw = str(payload)
        return max(1, len(raw) // 4)

    def _remember_expired(
        self,
        key: str,
        kind: str,
        tool_name: str,
        tool_args: Any,
        in_tok: int,
        pre_note: str,
        now: float,
    ) -> None:
        self._expired_calls[key] = (kind, tool_name, tool_args, in_tok, pre_note, now)
        self._expired_calls.move_to_end(key)
        while len(self._expired_calls) > self.max_expired_history:
            self._expired_calls.popitem(last=False)

    def _evict_stale_pending(self, now: float) -> None:
        if self.pending_ttl_s > 0:
            stale = [k for k, v in self._pending_calls.items() if (now - v[6]) > self.pending_ttl_s]
            for k in stale:
                kind, tool_name, tool_args, in_tok, res_id, pre_note, _ = self._pending_calls.pop(k)
                if res_id:
                    self.guard.release_reservation(res_id, note="pending_ttl_expired")
                self._remember_expired(k, kind, tool_name, tool_args, in_tok, pre_note, now)

    def release_all_pending(self) -> None:
        """Release any uncommitted reservations (e.g. if child server process dies)."""
        with self._lock:
            now = self._clock()
            for k, (kind, tool_name, tool_args, in_tok, res_id, pre_note, _) in list(self._pending_calls.items()):
                if res_id:
                    self.guard.release_reservation(res_id, note="proxy_shutdown")
                self._remember_expired(k, kind, tool_name, tool_args, in_tok, pre_note, now)
            self._pending_calls.clear()

    def _record_pre_dispatch_block(
        self,
        tool_name: str,
        status: str,
        note: str,
        sig: Optional[str] = None,
        *,
        consume_step: bool = False,
    ) -> None:
        with self.guard._lock:
            if consume_step:
                self.guard.step_count += 1
            rec = StepRecord(
                step_index=self.guard.step_count,
                timestamp_utc=time.time(),
                model=self.model,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                cumulative_cost_usd=round(self.guard.total_cost_usd, 6),
                tool_name=tool_name,
                tool_signature=sig,
                cost_source="unbilled",
                is_estimated=False,
                status=status,
                note=note,
                agent_id=self.guard.config.agent_id,
                org_id=self.guard.config.org_id,
            )
            self.guard._record_step(rec)

    def _should_block(self, note: str) -> bool:
        mode = self.guard.config.enforcement_mode
        if mode == "observe":
            return False
        if mode == "warn":
            warnings.warn(note, RuntimeWarning, stacklevel=3)
            return False
        return True

    def _process_client_msg(self, msg: Any) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
        if not isinstance(msg, dict):
            return msg, None

        method = msg.get("method")
        req_id = msg.get("id")
        now = self._clock()

        if method == "tools/list" and req_id is not None and self.inspect_tools_list:
            ctrl_key = json.dumps(req_id, sort_keys=True)
            with self._lock:
                self._evict_stale_pending(now)
                if ctrl_key in self._pending_calls or ctrl_key in self._control_ids:
                    return None, _make_jsonrpc_error(
                        req_id,
                        "AgentCostGuard rejected duplicate in-flight JSON-RPC request id.",
                        {"guard": "duplicate_id"},
                    )
                if len(self._pending_calls) >= self.max_pending_calls:
                    return None, _make_jsonrpc_error(
                        req_id,
                        f"AgentCostGuard rejected request: max_pending_calls ({self.max_pending_calls}) saturated.",
                        {"guard": "pending_overflow"},
                    )
                self._pending_calls[ctrl_key] = ("tools/list", "__tools_list__", {}, 0, None, "", now)
            return msg, None

        if method != "tools/call":
            if req_id is not None and method is not None:
                ctrl_key = json.dumps(req_id, sort_keys=True)
                with self._lock:
                    if ctrl_key in self._pending_calls or ctrl_key in self._control_ids:
                        return None, _make_jsonrpc_error(
                            req_id,
                            "AgentCostGuard rejected duplicate in-flight JSON-RPC request id.",
                            {"guard": "duplicate_id"},
                        )
                    self._control_ids[ctrl_key] = now
                    self._control_ids.move_to_end(ctrl_key)
                    while len(self._control_ids) > self.max_expired_history:
                        self._control_ids.popitem(last=False)
            return msg, None

        params = msg.get("params") or {}
        if not isinstance(params, dict):
            return msg, None

        tool_name = str(params.get("name") or "")
        tool_args = params.get("arguments", {})
        key: Optional[str] = json.dumps(req_id, sort_keys=True) if req_id is not None else None

        with self._lock:
            self._evict_stale_pending(now)
            if key is not None and (key in self._pending_calls or key in self._control_ids):
                return None, _make_jsonrpc_error(
                    req_id,
                    "AgentCostGuard rejected duplicate in-flight JSON-RPC request id.",
                    {"guard": "duplicate_id"},
                )
            if key is not None and len(self._pending_calls) >= self.max_pending_calls:
                self._record_pre_dispatch_block(
                    tool_name,
                    "blocked_pending_overflow",
                    f"max_pending_calls={self.max_pending_calls} reached",
                )
                return None, _make_jsonrpc_error(
                    req_id,
                    f"AgentCostGuard rejected tool call: max_pending_calls ({self.max_pending_calls}) saturated.",
                    {"guard": "pending_overflow"},
                )

            in_tok = self._estimate_tokens(params)
            res_model = self._reservation_model()
            csource = self._cost_source()
            pre_warnings: List[str] = []

            res_id: Optional[str] = None
            try:
                reservation = self.guard.reserve_budget(
                    res_model,
                    estimated_input_tokens=in_tok,
                    max_output_tokens=0,
                    estimated_cost_usd=0.0 if csource == "unbilled" else None,
                    cost_source=csource,
                    count_in_flight_step=True,
                )
                res_id = reservation.reservation_id
            except GuardError as exc:
                guard_tag = "unknown_model" if isinstance(exc, PolicyViolationError) else "budget_or_concurrency"
                if self._should_block(str(exc)):
                    self._record_pre_dispatch_block(tool_name, f"blocked_{guard_tag}", str(exc))
                    if req_id is None:
                        return None, None
                    return None, _make_jsonrpc_error(
                        req_id,
                        f"AgentCostGuard blocked tool call: {exc}",
                        {"guard": guard_tag},
                    )
                pre_warnings.append(str(exc))

            sig: Optional[str] = None
            try:
                sig = self.guard.check_tool_call(tool_name, tool_args, model=self.model, _always_raise=True)
                if self.guard.config.enforce_text_policies and tool_args:
                    arg_text = json.dumps(tool_args, ensure_ascii=False, default=str)
                    self.guard.check_text_policy(arg_text, source=f"mcp_args:{tool_name}", _always_raise=True)
            except GuardError as exc:
                if self._should_block(str(exc)):
                    if res_id:
                        self.guard.release_reservation(res_id, note="blocked_pre_dispatch")
                    self._record_pre_dispatch_block(tool_name, "blocked_tool", str(exc), sig=sig)
                    if req_id is None:
                        return None, None
                    guard_kind = "policy" if isinstance(exc, PolicyViolationError) else "loop"
                    return None, _make_jsonrpc_error(
                        req_id,
                        f"AgentCostGuard blocked tool call: {exc}",
                        {"guard": guard_kind},
                    )
                pre_warnings.append(str(exc))

            pre_note = "; ".join(pre_warnings)
            if key is not None:
                self._pending_calls[key] = (
                    "tools/call",
                    tool_name,
                    tool_args,
                    in_tok,
                    res_id,
                    pre_note,
                    now,
                )
            elif res_id is not None:
                self.guard.commit_reservation(
                    res_id,
                    model=res_model,
                    input_tokens=in_tok,
                    output_tokens=0,
                    tool_name=tool_name,
                    tool_args=tool_args,
                    explicit_cost_usd=0.0 if csource == "unbilled" else None,
                    cost_source=csource,
                    skip_tool_check=True,
                )

        return msg, None

    def handle_client_line(self, raw_line: str) -> Tuple[Optional[str], Optional[str]]:
        """Process one JSON-RPC line (single object or batch array) from MCP client."""
        stripped = raw_line.strip()
        if not stripped:
            return None, None
        try:
            msg = json.loads(stripped)
        except json.JSONDecodeError:
            return raw_line if raw_line.endswith("\n") else raw_line + "\n", None

        if isinstance(msg, list):
            fwds: List[Any] = []
            imms: List[Dict[str, Any]] = []
            for item in msg:
                fwd_item, imm_item = self._process_client_msg(item)
                if fwd_item is not None:
                    fwds.append(fwd_item)
                if imm_item is not None:
                    imms.append(imm_item)
            fwd_line = (json.dumps(fwds, ensure_ascii=False) + "\n") if fwds else None
            imm_line = (json.dumps(imms, ensure_ascii=False) + "\n") if imms else None
            return fwd_line, imm_line

        if isinstance(msg, dict):
            fwd_obj, imm_obj = self._process_client_msg(msg)
            fwd_line = (raw_line if raw_line.endswith("\n") else raw_line + "\n") if fwd_obj is not None else None
            imm_line = (json.dumps(imm_obj, ensure_ascii=False) + "\n") if imm_obj is not None else None
            return fwd_line, imm_line

        return raw_line if raw_line.endswith("\n") else raw_line + "\n", None

    def _inspect_tools_list_result(self, req_id: Any, result: Any, msg: Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(result, dict) and isinstance(result.get("tools"), list):
            report = self._catalog_verifier.inspect_tools_list(result["tools"])
            if not report["safe"]:
                note = (
                    f"[{self.guard.session_id}] MCP tools/list security check flagged "
                    f"poisoned={len(report['poisoned_tools'])}, rug_pulls={len(report['rug_pull_changes'])}"
                )
                if self._should_block(note):
                    self._record_pre_dispatch_block("__tools_list__", "blocked_policy", note)
                    return _make_jsonrpc_error(
                        req_id,
                        f"AgentCostGuard blocked unsafe MCP tool catalog: {note}",
                        {"guard": "catalog_security", **report},
                    )
                self._record_pre_dispatch_block(
                    "__tools_list__",
                    f"{self.guard.config.enforcement_mode}_policy",
                    note,
                )
        return msg

    def _process_server_msg(self, msg: Any) -> Optional[Any]:
        if not isinstance(msg, dict):
            return msg
        if "id" not in msg or msg.get("id") is None:
            # Server-to-client notifications must still pass security text scanning
            if msg.get("params") is not None:
                notif_txt = json.dumps(msg["params"], ensure_ascii=False, default=str)
                try:
                    self.guard.check_text_policy(notif_txt, source="mcp:server_notification", _always_raise=True)
                except PolicyViolationError as exc:
                    if self._should_block(str(exc)):
                        self._record_pre_dispatch_block("__notification__", "blocked_policy", str(exc))
                        return None
                    self._record_pre_dispatch_block(
                        "__notification__",
                        f"{self.guard.config.enforcement_mode}_policy",
                        str(exc),
                    )
            return msg

        req_id = msg["id"]
        key = json.dumps(req_id, sort_keys=True)
        now = self._clock()

        with self._lock:
            self._evict_stale_pending(now)
            pending = self._pending_calls.pop(key, None)

            if pending is None:
                if key in self._control_ids:
                    self._control_ids.pop(key, None)
                    result_text = _extract_mcp_message_untrusted_text(msg)
                    if result_text:
                        try:
                            self.guard.check_text_policy(result_text, source="mcp:control", _always_raise=True)
                        except PolicyViolationError as exc:
                            if self._should_block(str(exc)):
                                self._record_pre_dispatch_block("__control__", "blocked_policy", str(exc))
                                return _make_jsonrpc_error(
                                    req_id,
                                    f"AgentCostGuard blocked unsafe control response: {exc}",
                                    {"guard": "text_policy"},
                                )
                    return msg

                expired = self._expired_calls.pop(key, None)
                if expired is not None:
                    kind, tool_name, tool_args, in_tok, pre_note, _ = expired
                    is_expired_flag = True
                else:
                    kind = (
                        "tools/list"
                        if isinstance(msg.get("result"), dict) and isinstance(msg["result"].get("tools"), list)
                        else "tools/call"
                    )
                    tool_name = "__untracked_late_response__"
                    tool_args = {}
                    in_tok = 0
                    pre_note = "untracked_or_late_id"
                    is_expired_flag = False

                if kind == "tools/list":
                    inspected = self._inspect_tools_list_result(req_id, msg.get("result"), msg)
                    if inspected is not msg:
                        return inspected
                    if is_expired_flag and self.reject_expired_responses:
                        return _make_jsonrpc_error(
                            req_id,
                            "AgentCostGuard rejected late tools/list response after TTL expiration.",
                            {"guard": "expired_response"},
                        )
                    return msg

                result_text = _extract_mcp_message_untrusted_text(msg)
                out_tok = self._estimate_tokens(msg.get("result", msg.get("error", {})))
                res_model = self._reservation_model()
                csource = self._cost_source()
                late_status = "late_expired" if is_expired_flag else "late_untracked"
                late_note = pre_note or (
                    "late response after TTL expiration" if is_expired_flag else "untracked response id"
                )
                try:
                    self.guard._record_turn_internal(
                        model=res_model,
                        input_tokens=in_tok if is_expired_flag else 0,
                        output_tokens=out_tok,
                        cached_input_tokens=0,
                        cache_write_tokens=0,
                        extra_reasoning_tokens=0,
                        reasoning_tokens=0,
                        tool_name=tool_name,
                        tool_args=tool_args,
                        explicit_cost_usd=0.0 if csource == "unbilled" else None,
                        untrusted_text=result_text or None,
                        reservation_id=None,
                        cost_source=csource,
                        event_id=None,
                        skip_tool_check=True,
                        status_override=late_status,
                        note_override=late_note,
                    )
                except PolicyViolationError as exc:
                    return _make_jsonrpc_error(
                        req_id,
                        f"AgentCostGuard blocked unsafe late/untracked tool output: {exc}",
                        {"guard": "text_policy", "tool": tool_name},
                    )
                except BudgetExceededError as exc:
                    return _make_jsonrpc_error(
                        req_id,
                        f"AgentCostGuard budget exceeded on late/untracked response: {exc}",
                        {"guard": "budget", "tool": tool_name},
                    )

                if is_expired_flag and self.reject_expired_responses:
                    return _make_jsonrpc_error(
                        req_id,
                        f"AgentCostGuard rejected expired late response for '{tool_name}'.",
                        {"guard": "expired_response", "tool": tool_name},
                    )
                return msg

            kind, tool_name, tool_args, in_tok, res_id, pre_note, _ = pending

            if kind == "tools/list":
                return self._inspect_tools_list_result(req_id, msg.get("result"), msg)

            result_text = _extract_mcp_message_untrusted_text(msg)
            out_tok = self._estimate_tokens(msg.get("result", msg.get("error", {})))
            res_model = self._reservation_model()
            csource = self._cost_source()
            warn_status = f"{self.guard.config.enforcement_mode}_tool" if pre_note else None

            try:
                if res_id is not None:
                    self.guard.commit_reservation(
                        res_id,
                        model=res_model,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        tool_name=tool_name,
                        tool_args=tool_args,
                        explicit_cost_usd=0.0 if csource == "unbilled" else None,
                        untrusted_text=result_text or None,
                        cost_source=csource,
                        skip_tool_check=True,
                        status_override=warn_status,
                        note_override=pre_note or None,
                    )
                else:
                    self.guard._record_turn_internal(
                        model=res_model,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        cached_input_tokens=0,
                        cache_write_tokens=0,
                        extra_reasoning_tokens=0,
                        reasoning_tokens=0,
                        tool_name=tool_name,
                        tool_args=tool_args,
                        explicit_cost_usd=0.0 if csource == "unbilled" else None,
                        untrusted_text=result_text or None,
                        reservation_id=None,
                        cost_source=csource,
                        event_id=None,
                        skip_tool_check=False,
                        status_override=warn_status,
                        note_override=pre_note or None,
                    )
            except PolicyViolationError as exc:
                return _make_jsonrpc_error(
                    req_id,
                    f"AgentCostGuard blocked unsafe tool output: {exc}",
                    {"guard": "text_policy", "tool": tool_name},
                )
            except BudgetExceededError as exc:
                return _make_jsonrpc_error(
                    req_id,
                    f"AgentCostGuard budget exceeded on tool response: {exc}",
                    {"guard": "budget", "tool": tool_name},
                )

        return msg

    def handle_server_line(self, raw_line: str) -> Optional[str]:
        """Process one JSON-RPC line (single object or batch array) from child MCP server."""
        stripped = raw_line.strip()
        if not stripped:
            return None
        try:
            msg = json.loads(stripped)
        except json.JSONDecodeError:
            return raw_line if raw_line.endswith("\n") else raw_line + "\n"

        if isinstance(msg, list):
            out_items = [self._process_server_msg(item) for item in msg]
            filtered = [x for x in out_items if x is not None]
            return (json.dumps(filtered, ensure_ascii=False) + "\n") if filtered else None

        if isinstance(msg, dict):
            processed = self._process_server_msg(msg)
            if processed is None:
                return None
            if processed is msg:
                return raw_line if raw_line.endswith("\n") else raw_line + "\n"
            return json.dumps(processed, ensure_ascii=False) + "\n"

        return raw_line if raw_line.endswith("\n") else raw_line + "\n"


def run_mcp_stdio_proxy(
    command: Sequence[str],
    guard: SessionGuard,
    client_in: Optional[TextIO] = None,
    client_out: Optional[TextIO] = None,
    err_out: Optional[TextIO] = None,
    model: str = "mcp-stdio",
) -> int:
    """Spawn child MCP server command and proxy stdio JSON-RPC messages through SessionGuard."""
    if not command:
        raise ValueError("Missing target MCP server command after '--'.")

    c_in = client_in or sys.stdin
    c_out = client_out or sys.stdout
    c_err = err_out or sys.stderr
    proxy = MCPStdioProxy(guard=guard, model=model)
    out_lock = threading.Lock()

    # Explicit caller-configured MCP server argv with shell=False
    proc = subprocess.Popen(  # noqa: S603  # nosec B603
        list(command),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=c_err,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    if proc.stdin is None or proc.stdout is None:
        proc.kill()
        raise RuntimeError("Failed to attach stdio pipes to child MCP server process.")
    proc_stdin = proc.stdin
    proc_stdout = proc.stdout

    def write_client(line: str) -> None:
        with out_lock:
            c_out.write(line)
            c_out.flush()

    def pump_server() -> None:
        for line in proc_stdout:
            out_line = proxy.handle_server_line(line)
            if out_line is not None:
                write_client(out_line)

    reader_thread = threading.Thread(target=pump_server, daemon=True)
    reader_thread.start()

    try:
        for line in c_in:
            fwd_line, immediate_reply = proxy.handle_client_line(line)
            if immediate_reply is not None:
                write_client(immediate_reply)
            if fwd_line is not None:
                proc_stdin.write(fwd_line)
                proc_stdin.flush()
    except BrokenPipeError:
        pass
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass

    rc = proc.wait()
    reader_thread.join(timeout=2.0)
    proxy.release_all_pending()
    try:
        proc.stdout.close()
    except OSError:
        pass
    return rc
