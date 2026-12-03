"""Zero-dependency duck-typed usage extractors for OpenAI, Anthropic, Gemini, and local models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class ExtractedUsage:
    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    extra_reasoning_tokens: int = 0
    provider: str = "unknown"
    response_id: Optional[str] = None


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
    """Extract normalized token usage + response_id without SDK imports."""
    resolved_model = model or _get(response, "model") or _get(response, "model_version")
    raw_resp_id = _get(response, "id") or _get(response, "response_id")
    resp_id = str(raw_resp_id) if isinstance(raw_resp_id, str) and raw_resp_id.strip() else None

    # 1. Google Gemini (`usage_metadata`)
    gemini_meta = _get(response, "usage_metadata")
    if gemini_meta is not None:
        prompt_tok = _as_int(_get(gemini_meta, "prompt_token_count"))
        cand_tok = _as_int(
            _get(gemini_meta, "candidates_token_count")
            or _get(gemini_meta, "output_token_count")
        )
        cached_tok = _as_int(_get(gemini_meta, "cached_content_token_count"))
        thoughts_tok = _as_int(_get(gemini_meta, "thoughts_token_count"))
        total_tok = _as_int(_get(gemini_meta, "total_token_count"))

        extra_reasoning = 0
        if thoughts_tok > 0:
            if total_tok == 0 or total_tok >= (prompt_tok + cand_tok + thoughts_tok):
                extra_reasoning = thoughts_tok

        if not resolved_model:
            resolved_model = "gemini-2.5-flash"
        return ExtractedUsage(
            model=str(resolved_model),
            input_tokens=prompt_tok,
            output_tokens=cand_tok,
            cached_input_tokens=cached_tok,
            cache_write_tokens=0,
            reasoning_tokens=thoughts_tok,
            extra_reasoning_tokens=extra_reasoning,
            provider="gemini",
            response_id=resp_id,
        )

    # 2. OpenAI / Anthropic / DeepSeek (`usage`)
    usage = _get(response, "usage")
    if usage is not None:
        if _get(usage, "prompt_tokens") is not None or _get(usage, "completion_tokens") is not None:
            in_tok = _as_int(_get(usage, "prompt_tokens"))
            out_tok = _as_int(_get(usage, "completion_tokens"))
            details = _get(usage, "prompt_tokens_details")
            cached_tok = _as_int(_get(details, "cached_tokens") or _get(usage, "prompt_cache_hit_tokens"))
            comp_details = _get(usage, "completion_tokens_details")
            reasoning_tok = _as_int(_get(comp_details, "reasoning_tokens"))
            if not resolved_model:
                resolved_model = "gpt-4o"
            return ExtractedUsage(
                model=str(resolved_model),
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_input_tokens=cached_tok,
                cache_write_tokens=0,
                reasoning_tokens=reasoning_tok,
                extra_reasoning_tokens=0,
                provider="openai",
                response_id=resp_id,
            )

        if _get(usage, "input_tokens") is not None or _get(usage, "output_tokens") is not None:
            raw_in_tok = _as_int(_get(usage, "input_tokens"))
            out_tok = _as_int(_get(usage, "output_tokens"))
            anthropic_cache_read = _get(usage, "cache_read_input_tokens")
            anthropic_cache_write = _get(usage, "cache_creation_input_tokens")
            is_anthropic = (
                anthropic_cache_read is not None
                or anthropic_cache_write is not None
                or (isinstance(resolved_model, str) and "claude" in resolved_model.lower())
            )
            if is_anthropic:
                c_read = _as_int(anthropic_cache_read)
                c_write = _as_int(anthropic_cache_write)
                total_in = raw_in_tok + c_read + c_write
                return ExtractedUsage(
                    model=str(resolved_model or "claude-3.7-sonnet"),
                    input_tokens=total_in,
                    output_tokens=out_tok,
                    cached_input_tokens=c_read,
                    cache_write_tokens=c_write,
                    reasoning_tokens=0,
                    extra_reasoning_tokens=0,
                    provider="anthropic",
                    response_id=resp_id,
                )

            details = _get(usage, "input_tokens_details")
            cached_tok = _as_int(_get(details, "cached_tokens"))
            out_details = _get(usage, "output_tokens_details")
            reasoning_tok = _as_int(_get(out_details, "reasoning_tokens"))
            return ExtractedUsage(
                model=str(resolved_model or "gpt-4.1"),
                input_tokens=raw_in_tok,
                output_tokens=out_tok,
                cached_input_tokens=cached_tok,
                cache_write_tokens=0,
                reasoning_tokens=reasoning_tok,
                extra_reasoning_tokens=0,
                provider="openai",
                response_id=resp_id,
            )

    # 3. Ollama native `/api/generate` or `/api/chat` style
    if _get(response, "prompt_eval_count") is not None or _get(response, "eval_count") is not None:
        in_tok = _as_int(_get(response, "prompt_eval_count"))
        out_tok = _as_int(_get(response, "eval_count"))
        return ExtractedUsage(
            model=str(resolved_model or "local/llama"),
            input_tokens=in_tok,
            output_tokens=out_tok,
            provider="local",
            response_id=resp_id,
        )

    raise ValueError(
        "Could not extract token usage from LLM response. "
        "Expected `.usage` (OpenAI/Anthropic), `.usage_metadata` (Gemini), or Ollama counts."
    )
