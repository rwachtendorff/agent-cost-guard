"""Lightweight zero-dependency integrations for Hermes, OpenAI, Anthropic, Gemini, and LangChain-style loops."""

from __future__ import annotations

from typing import Any, Callable, Optional, TypeVar

from .adapters import extract_usage_from_response
from .guard import SessionGuard, StepRecord

T = TypeVar("T")


def guarded_llm_call(
    guard: SessionGuard,
    model: str,
    fn: Callable[[], T],
    *,
    estimated_input_tokens: int = 1000,
    max_output_tokens: int = 500,
    cached_input_tokens: int = 0,
    tool_name: Optional[str] = None,
    tool_args: Any = None,
    untrusted_text_extractor: Optional[Callable[[T], Optional[str]]] = None,
) -> tuple[T, StepRecord]:
    """Execute an LLM call with preventive budget reservation and post-call reconciliation.

    Guarantees pre-call refusal when ``(spent + reserved + worst_case) > max_cost_usd``.
    Releases reservation cleanly if ``fn()`` raises a network/provider exception.
    """
    reservation = guard.reserve_budget(
        model=model,
        estimated_input_tokens=estimated_input_tokens,
        max_output_tokens=max_output_tokens,
        cached_input_tokens=cached_input_tokens,
    )
    try:
        response = fn()
    except Exception:
        guard.release_reservation(reservation.reservation_id)
        raise

    usage = extract_usage_from_response(response, model=model)
    untrusted = untrusted_text_extractor(response) if untrusted_text_extractor else None
    record = guard.commit_reservation(
        reservation.reservation_id,
        model=usage.model,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cached_input_tokens=usage.cached_input_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        extra_reasoning_tokens=usage.extra_reasoning_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        tool_name=tool_name,
        tool_args=tool_args,
        untrusted_text=untrusted,
        event_id=usage.response_id,
    )
    return response, record


class AgentLifecycleHook:
    """Framework-agnostic callback hook (Hermes / LangChain / CrewAI / custom agent loops)."""

    def __init__(self, guard: SessionGuard, default_model: str = "gemini-2.5-flash") -> None:
        self.guard = guard
        self.default_model = default_model

    def before_llm_call(
        self,
        *,
        model: Optional[str] = None,
        estimated_input_tokens: int = 1000,
        max_output_tokens: int = 500,
    ) -> str:
        res = self.guard.reserve_budget(
            model or self.default_model,
            estimated_input_tokens=estimated_input_tokens,
            max_output_tokens=max_output_tokens,
        )
        return res.reservation_id

    def after_llm_call(
        self,
        reservation_id: str,
        response: Any,
        *,
        model: Optional[str] = None,
    ) -> StepRecord:
        usage = extract_usage_from_response(response, model=model or self.default_model)
        return self.guard.commit_reservation(
            reservation_id,
            model=usage.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            extra_reasoning_tokens=usage.extra_reasoning_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            event_id=usage.response_id,
        )

    def on_llm_error(self, reservation_id: str) -> None:
        self.guard.release_reservation(reservation_id)

    def before_tool_call(self, tool_name: str, tool_args: Any = None, *, model: Optional[str] = None) -> str:
        return self.guard.check_tool_call(tool_name, tool_args, model=model or self.default_model)

    def after_tool_call(self, tool_name: str, output_text: str, *, is_error: bool = False) -> None:
        if output_text:
            self.guard.check_text_policy(output_text, source=f"tool:{tool_name}")
            self.guard.report_tool_outcome(tool_name, output_text, is_error=is_error)
