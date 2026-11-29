"""Core runtime guardrails: budget caps, tool loop detection, and safety policy checks."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Tuple

from .adapters import ExtractedUsage, extract_usage_from_response
from .pricing import estimate_cost_usd


class GuardError(RuntimeError):
    """Base error raised when an agent violates an execution guardrail."""


class BudgetExceededError(GuardError):
    """Raised when USD, token, or turn limits are exceeded."""


class LoopDetectedError(GuardError):
    """Raised when repetitive or oscillating tool calls indicate an infinite loop."""


class PolicyViolationError(GuardError):
    """Raised when a tool call or output triggers a security/safety policy."""


DEFAULT_INJECTION_PATTERNS: Tuple[str, ...] = (
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(your\s+)?system\s+prompt",
    r"exfiltrate\s+(secrets|tokens|env|credentials)",
    r"curl\s+[^|;]*\$\{?[A-Z0-9_]*(KEY|TOKEN|SECRET|PASSWORD)",
)


@dataclass
class GuardConfig:
    max_cost_usd: float = 1.00
    max_total_tokens: int = 250_000
    max_steps: int = 40
    repeat_tool_threshold: int = 3
    oscillation_window: int = 6
    blocked_tools: Tuple[str, ...] = ()
    injection_patterns: Tuple[str, ...] = DEFAULT_INJECTION_PATTERNS
    enforce_text_policies: bool = True
    jsonl_log_path: Optional[str] = None


@dataclass
class StepRecord:
    step_index: int
    timestamp_utc: float
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cumulative_cost_usd: float
    tool_name: Optional[str] = None
    tool_signature: Optional[str] = None
    status: str = "ok"
    note: str = ""


def _normalize_signature(tool_name: str, args: Any) -> str:
    try:
        serialized = json.dumps(args, sort_keys=True, ensure_ascii=True, default=str)
    except TypeError:
        serialized = repr(args)
    digest = hashlib.sha256(f"{tool_name}:{serialized}".encode("utf-8")).hexdigest()[:12]
    return f"{tool_name}#{digest}"


class SessionGuard:
    """Stateful circuit breaker for a single autonomous agent session."""

    def __init__(self, session_id: str, config: Optional[GuardConfig] = None) -> None:
        self.session_id = session_id
        self.config = config or GuardConfig()
        self.total_cost_usd: float = 0.0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.step_count: int = 0
        self.history: List[StepRecord] = []
        self._recent_sigs: Deque[str] = deque(maxlen=max(8, self.config.oscillation_window * 2))
        self._compiled_patterns = [
            re.compile(pat, re.IGNORECASE) for pat in self.config.injection_patterns
        ]
        if self.config.jsonl_log_path:
            Path(self.config.jsonl_log_path).parent.mkdir(parents=True, exist_ok=True)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    def _append_log(self, record: StepRecord) -> None:
        if not self.config.jsonl_log_path:
            return
        payload = {"session_id": self.session_id, **asdict(record)}
        with open(self.config.jsonl_log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def check_text_policy(self, text: str, source: str = "tool_output") -> None:
        """Inspect untrusted tool output or prompt chunks for injection/exfiltration patterns."""
        if not self.config.enforce_text_policies or not text:
            return
        for regex in self._compiled_patterns:
            if regex.search(text):
                raise PolicyViolationError(
                    f"[{self.session_id}] Policy violation detected in {source}: "
                    f"matched pattern '{regex.pattern}'"
                )

    def check_tool_call(self, tool_name: str, args: Any = None) -> str:
        """Validate a tool invocation before executing it; detects blocks and loops."""
        if tool_name in self.config.blocked_tools:
            raise PolicyViolationError(
                f"[{self.session_id}] Tool '{tool_name}' is blocked by policy."
            )

        sig = _normalize_signature(tool_name, args)
        self._recent_sigs.append(sig)

        # 1. Consecutive identical tool+args calls
        thresh = self.config.repeat_tool_threshold
        if thresh > 0 and len(self._recent_sigs) >= thresh:
            tail = list(self._recent_sigs)[-thresh:]
            if len(set(tail)) == 1:
                raise LoopDetectedError(
                    f"[{self.session_id}] Loop detected: '{tool_name}' called {thresh} "
                    f"consecutive times with identical arguments ({sig})."
                )

        # 2. Two-step ping-pong oscillation (A -> B -> A -> B -> A -> B)
        win = self.config.oscillation_window
        if win >= 4 and win % 2 == 0 and len(self._recent_sigs) >= win:
            tail = list(self._recent_sigs)[-win:]
            a, b = tail[0], tail[1]
            if a != b and all(tail[i] == (a if i % 2 == 0 else b) for i in range(win)):
                raise LoopDetectedError(
                    f"[{self.session_id}] Oscillating loop detected across {win} calls: "
                    f"{a} <-> {b}."
                )

        return sig

    def record_turn(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        tool_name: Optional[str] = None,
        tool_args: Any = None,
        cached_input_tokens: int = 0,
        explicit_cost_usd: Optional[float] = None,
        untrusted_text: Optional[str] = None,
    ) -> StepRecord:
        """Record an LLM turn + optional tool invocation and enforce all caps."""
        self.step_count += 1
        if self.step_count > self.config.max_steps:
            rec = StepRecord(
                step_index=self.step_count,
                timestamp_utc=time.time(),
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=0.0,
                cumulative_cost_usd=round(self.total_cost_usd, 6),
                tool_name=tool_name,
                status="blocked_max_steps",
                note=f"Exceeded max_steps={self.config.max_steps}",
            )
            self.history.append(rec)
            self._append_log(rec)
            raise BudgetExceededError(
                f"[{self.session_id}] Step limit exceeded ({self.step_count} > {self.config.max_steps})."
            )

        sig: Optional[str] = None
        if tool_name:
            try:
                sig = self.check_tool_call(tool_name, tool_args)
            except GuardError as exc:
                rec = StepRecord(
                    step_index=self.step_count,
                    timestamp_utc=time.time(),
                    model=model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=0.0,
                    cumulative_cost_usd=round(self.total_cost_usd, 6),
                    tool_name=tool_name,
                    status="blocked_tool",
                    note=str(exc),
                )
                self.history.append(rec)
                self._append_log(rec)
                raise

        if untrusted_text:
            try:
                self.check_text_policy(untrusted_text, source=tool_name or "llm_context")
            except PolicyViolationError as exc:
                rec = StepRecord(
                    step_index=self.step_count,
                    timestamp_utc=time.time(),
                    model=model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=0.0,
                    cumulative_cost_usd=round(self.total_cost_usd, 6),
                    tool_name=tool_name,
                    tool_signature=sig,
                    status="blocked_policy",
                    note=str(exc),
                )
                self.history.append(rec)
                self._append_log(rec)
                raise

        step_cost = (
            float(explicit_cost_usd)
            if explicit_cost_usd is not None
            else estimate_cost_usd(
                model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
            )
        )

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_cost_usd = round(self.total_cost_usd + step_cost, 8)

        status = "ok"
        note = ""
        error_to_raise: Optional[Exception] = None

        if self.total_cost_usd > self.config.max_cost_usd:
            status = "blocked_budget_usd"
            note = f"Cost ${self.total_cost_usd:.4f} > cap ${self.config.max_cost_usd:.4f}"
            error_to_raise = BudgetExceededError(f"[{self.session_id}] {note}")
        elif self.total_tokens > self.config.max_total_tokens:
            status = "blocked_budget_tokens"
            note = f"Tokens {self.total_tokens} > cap {self.config.max_total_tokens}"
            error_to_raise = BudgetExceededError(f"[{self.session_id}] {note}")

        rec = StepRecord(
            step_index=self.step_count,
            timestamp_utc=time.time(),
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=round(step_cost, 6),
            cumulative_cost_usd=round(self.total_cost_usd, 6),
            tool_name=tool_name,
            tool_signature=sig,
            status=status,
            note=note,
        )
        self.history.append(rec)
        self._append_log(rec)

        if error_to_raise is not None:
            raise error_to_raise
        return rec

    def record_llm_response(
        self,
        response: Any,
        model: Optional[str] = None,
        tool_name: Optional[str] = None,
        tool_args: Any = None,
        explicit_cost_usd: Optional[float] = None,
        untrusted_text: Optional[str] = None,
    ) -> StepRecord:
        """Record a raw OpenAI, Anthropic, or Gemini response object/dict using duck-typing."""
        usage: ExtractedUsage = extract_usage_from_response(response, model=model)
        return self.record_turn(
            model=usage.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            tool_name=tool_name,
            tool_args=tool_args,
            explicit_cost_usd=explicit_cost_usd,
            untrusted_text=untrusted_text,
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "steps": self.step_count,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "remaining_budget_usd": round(max(0.0, self.config.max_cost_usd - self.total_cost_usd), 6),
        }

    def guard_loop(self, max_iterations: Optional[int] = None) -> Iterable[int]:
        """Safe iterator for agent loops that automatically honors max_steps & budget."""
        limit = min(max_iterations, self.config.max_steps) if max_iterations else self.config.max_steps
        for idx in range(1, limit + 1):
            if self.total_cost_usd > self.config.max_cost_usd:
                raise BudgetExceededError(
                    f"[{self.session_id}] Budget cap reached before iteration {idx}."
                )
            yield idx
