"""Zero-dependency MCP (Model Context Protocol) STDIO circuit-breaker proxy.

Wraps any stdio MCP server (e.g. Claude Desktop, Cursor, Windsurf, Cline, Hermes)
without changing a single line of server or client code. Intercepts JSON-RPC 2.0
``tools/call`` requests and responses to enforce:

- Blocked tools policy (``--blocked-tools``)
- Identical retry loop & ping-pong oscillation breakers (``LoopDetectedError``)
- Max tool step limits (``BudgetExceededError``)
- Prompt-injection / secret-exfiltration scanning on MCP tool outputs
- JSONL audit logging compatible with ``agent-cost-guard report``
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from typing import Any, BinaryIO, Dict, IO, List, Optional, Sequence, TextIO, Tuple

from .guard import BudgetExceededError, GuardConfig, GuardError, PolicyViolationError, SessionGuard, StepRecord


JSONRPC_GUARD_ERROR_CODE = -32000


def _extract_mcp_result_text(result: Any) -> str:
    if not isinstance(result, dict):
        return ""
    parts: List[str] = []
    content = result.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
    elif isinstance(content, str):
        parts.append(content)
    if isinstance(result.get("structuredContent"), (dict, list)):
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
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
    ) -> None:
        self.guard = guard
        self.model = model
        self.estimate_tokens_from_chars = estimate_tokens_from_chars
        self._lock = threading.Lock()
        self._pending_calls: Dict[str, Tuple[str, Any, int]] = {}

    def _estimate_tokens(self, payload: Any) -> int:
        if not self.estimate_tokens_from_chars:
            return 0
        try:
            raw = json.dumps(payload, ensure_ascii=False, default=str)
        except TypeError:
            raw = str(payload)
        return max(1, len(raw) // 4)

    def _record_blocked(self, tool_name: str, status: str, note: str, sig: Optional[str] = None) -> None:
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
            status=status,
            note=note,
        )
        self.guard.history.append(rec)
        self.guard._append_log(rec)

    def handle_client_line(self, raw_line: str) -> Tuple[Optional[str], Optional[str]]:
        """Process one JSON-RPC line from MCP client.

        Returns ``(forward_to_server_line, immediate_reply_to_client_line)``.
        """
        stripped = raw_line.strip()
        if not stripped:
            return None, None
        try:
            msg = json.loads(stripped)
        except json.JSONDecodeError:
            return raw_line if raw_line.endswith("\n") else raw_line + "\n", None

        if not isinstance(msg, dict) or msg.get("method") != "tools/call":
            return raw_line if raw_line.endswith("\n") else raw_line + "\n", None

        params = msg.get("params") or {}
        if not isinstance(params, dict):
            return raw_line if raw_line.endswith("\n") else raw_line + "\n", None

        tool_name = str(params.get("name") or "")
        tool_args = params.get("arguments", {})
        req_id = msg.get("id")

        with self._lock:
            next_step = self.guard.step_count + 1
            if next_step > self.guard.config.max_steps:
                self.guard.step_count = next_step
                exc = BudgetExceededError(
                    f"[{self.guard.session_id}] Step limit exceeded ({next_step} > {self.guard.config.max_steps})."
                )
                self._record_blocked(tool_name, "blocked_max_steps", str(exc))
                if req_id is None:
                    return None, None
                reply = _make_jsonrpc_error(req_id, f"AgentCostGuard blocked tool call: {exc}", {"guard": "max_steps"})
                return None, json.dumps(reply, ensure_ascii=False) + "\n"

            try:
                self.guard.check_tool_call(tool_name, tool_args)
            except GuardError as exc:
                self.guard.step_count = next_step
                self._record_blocked(tool_name, "blocked_tool", str(exc))
                if req_id is None:
                    return None, None
                guard_kind = "policy" if isinstance(exc, PolicyViolationError) else "loop"
                reply = _make_jsonrpc_error(req_id, f"AgentCostGuard blocked tool call: {exc}", {"guard": guard_kind})
                return None, json.dumps(reply, ensure_ascii=False) + "\n"

            in_tok = self._estimate_tokens(params)
            if req_id is not None:
                self._pending_calls[json.dumps(req_id, sort_keys=True)] = (tool_name, tool_args, in_tok)

        return raw_line if raw_line.endswith("\n") else raw_line + "\n", None

    def handle_server_line(self, raw_line: str) -> Optional[str]:
        """Process one JSON-RPC line from child MCP server and return line for client."""
        stripped = raw_line.strip()
        if not stripped:
            return None
        try:
            msg = json.loads(stripped)
        except json.JSONDecodeError:
            return raw_line if raw_line.endswith("\n") else raw_line + "\n"

        if not isinstance(msg, dict) or "id" not in msg or msg.get("id") is None:
            return raw_line if raw_line.endswith("\n") else raw_line + "\n"

        key = json.dumps(msg["id"], sort_keys=True)
        with self._lock:
            pending = self._pending_calls.pop(key, None)
            if pending is None:
                return raw_line if raw_line.endswith("\n") else raw_line + "\n"
            tool_name, tool_args, in_tok = pending
            result_text = _extract_mcp_result_text(msg.get("result"))
            out_tok = self._estimate_tokens(msg.get("result", {}))

            if result_text:
                try:
                    self.guard.check_text_policy(result_text, source=f"mcp:{tool_name}")
                except PolicyViolationError as exc:
                    self.guard.step_count += 1
                    self._record_blocked(tool_name, "blocked_policy", str(exc))
                    reply = _make_jsonrpc_error(
                        msg["id"],
                        f"AgentCostGuard blocked unsafe tool output: {exc}",
                        {"guard": "text_policy", "tool": tool_name},
                    )
                    return json.dumps(reply, ensure_ascii=False) + "\n"

            # Record completed turn without re-running loop check (already checked pre-dispatch)
            self.guard.step_count += 1
            self.guard.total_input_tokens += in_tok
            self.guard.total_output_tokens += out_tok
            rec = StepRecord(
                step_index=self.guard.step_count,
                timestamp_utc=time.time(),
                model=self.model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=0.0,
                cumulative_cost_usd=round(self.guard.total_cost_usd, 6),
                tool_name=tool_name,
                status="ok",
                note="mcp_stdio_call",
            )
            self.guard.history.append(rec)
            self.guard._append_log(rec)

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

    proc = subprocess.Popen(
        list(command),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=c_err,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def write_client(line: str) -> None:
        with out_lock:
            c_out.write(line)
            c_out.flush()

    def pump_server() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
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
                proc.stdin.write(fwd_line)
                proc.stdin.flush()
    except BrokenPipeError:
        pass
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass

    rc = proc.wait()
    reader_thread.join(timeout=2.0)
    try:
        proc.stdout.close()
    except OSError:
        pass
    return rc
