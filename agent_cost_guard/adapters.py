"""Zero-dependency duck-typed usage extractors for OpenAI, Anthropic, and Gemini responses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class ExtractedUsage:
    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    provider: str = "unknown"


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _as_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        return default


def extract_usage_from_response(
    response: Any,
    model: Optional[str] = None,
) -> ExtractedUsage:
    """Extract (model, input_tokens, output_tokens, cached_input_tokens) without SDK imports.

    Supports:
    - Google Gemini (`usage_metadata`: `prompt_token_count`, `candidates_token_count`, `cached_content_token_count`)
    - OpenAI Chat Completions (`usage`: `prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens`)
    - OpenAI Responses API & Anthropic Messages (`usage`: `input_tokens`, `output_tokens`, `cache_read_input_tokens` / `input_tokens_details.cached_tokens`)
    """
    resolved_model = model or _get(response, "model") or _get(response, "model_version")

    # 1. Google Gemini (`usage_metadata`)
    gemini_meta = _get(response, "usage_metadata")
    if gemini_meta is not None:
        prompt_tok = _as_int(_get(gemini_meta, "prompt_token_count"))
        cand_tok = _as_int(
            _get(gemini_meta, "candidates_token_count")
            or _get(gemini_meta, "output_token_count")
        )
        cached_tok = _as_int(_get(gemini_meta, "cached_content_token_count"))
        if not resolved_model:
            resolved_model = "gemini-2.5-flash"
        return ExtractedUsage(
            model=str(resolved_model),
            input_tokens=prompt_tok,
            output_tokens=cand_tok,
            cached_input_tokens=cached_tok,
            provider="gemini",
        )

    # 2. OpenAI / Anthropic (`usage`)
    usage = _get(response, "usage")
    if usage is not None:
        # OpenAI Chat Completions style
        if _get(usage, "prompt_tokens") is not None or _get(usage, "completion_tokens") is not None:
            in_tok = _as_int(_get(usage, "prompt_tokens"))
            out_tok = _as_int(_get(usage, "completion_tokens"))
            details = _get(usage, "prompt_tokens_details")
            cached_tok = _as_int(_get(details, "cached_tokens"))
            if not resolved_model:
                resolved_model = "gpt-4o"
            return ExtractedUsage(
                model=str(resolved_model),
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_input_tokens=cached_tok,
                provider="openai",
            )

        # OpenAI Responses API / Anthropic Messages style
        if _get(usage, "input_tokens") is not None or _get(usage, "output_tokens") is not None:
            in_tok = _as_int(_get(usage, "input_tokens"))
            out_tok = _as_int(_get(usage, "output_tokens"))
            anthropic_cached = _get(usage, "cache_read_input_tokens")
            if anthropic_cached is not None:
                cached_tok = _as_int(anthropic_cached)
                provider = "anthropic"
                fallback_model = "claude-3.7-sonnet"
            else:
                details = _get(usage, "input_tokens_details")
                cached_tok = _as_int(_get(details, "cached_tokens"))
                provider = "openai"
                fallback_model = "gpt-4.1"
            return ExtractedUsage(
                model=str(resolved_model or fallback_model),
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_input_tokens=cached_tok,
                provider=provider,
            )

    raise ValueError(
        "Could not extract token usage from LLM response. "
        "Expected `.usage` (OpenAI/Anthropic) or `.usage_metadata` (Gemini)."
    )
