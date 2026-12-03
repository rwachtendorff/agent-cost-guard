"""Versioned, provider-aware LLM token pricing registry (USD per 1M tokens).

Includes catalog version, effective dates, official vendor pricing URLs,
differentiated cache read/write multipliers, modality rates (standard/batch/flex),
and configurable policies for unknown models.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Dict, Literal, Optional, Tuple

PRICING_CATALOG_VERSION = "2026-12-01"

PRICING_CATALOG_SOURCES: Dict[str, str] = {
    "openai": "https://openai.com/api/pricing/",
    "anthropic": "https://www.anthropic.com/pricing",
    "gemini": "https://ai.google.dev/gemini-api/docs/pricing",
    "deepseek": "https://api-docs.deepseek.com/quick_start/pricing",
    "local": "self-hosted://zero-api-cost",
}

UnknownModelPolicy = Literal[
    "error",
    "strict",
    "warn_conservative",
    "fallback_conservative",
]
PricingModality = Literal["standard", "batch", "flex"]

DEFAULT_CONSERVATIVE_RATES: Tuple[float, float] = (15.00, 75.00)


@dataclass(frozen=True)
class ModelRateSpec:
    input_usd_per_1m: float
    output_usd_per_1m: float
    cached_read_discount: float = 0.25
    cache_write_multiplier: float = 1.0
    provider: str = "unknown"
    effective_date: str = PRICING_CATALOG_VERSION
    source_url: str = ""
    batch_discount: float = 0.50
    flex_discount: float = 0.50
    supports_reasoning: bool = False


MODEL_RATE_SPECS: Dict[str, ModelRateSpec] = {
    # Google Gemini (cached context read = 0.25x standard input; thoughts billed at output rate)
    "gemini-2.5-pro": ModelRateSpec(
        1.25, 10.00, 0.25, 1.0, "gemini", "2026-11-01", PRICING_CATALOG_SOURCES["gemini"], 0.50, 0.50, True
    ),
    "gemini-2.5-flash": ModelRateSpec(
        0.15, 0.60, 0.25, 1.0, "gemini", "2026-11-01", PRICING_CATALOG_SOURCES["gemini"], 0.50, 0.50, True
    ),
    "gemini-2.5-flash-lite": ModelRateSpec(
        0.10, 0.40, 0.25, 1.0, "gemini", "2026-11-01", PRICING_CATALOG_SOURCES["gemini"], 0.50, 0.50, False
    ),
    "gemini-2.0-flash": ModelRateSpec(
        0.10, 0.40, 0.25, 1.0, "gemini", "2026-11-01", PRICING_CATALOG_SOURCES["gemini"], 0.50, 1.0, False
    ),
    "gemini-2.0-flash-lite": ModelRateSpec(
        0.075, 0.30, 0.25, 1.0, "gemini", "2026-11-01", PRICING_CATALOG_SOURCES["gemini"], 0.50, 1.0, False
    ),
    # OpenAI (GPT-5/4.1 cached read = 0.10x/0.25x, GPT-4o/o-series = 0.50x; batch/flex = 0.50x)
    "gpt-5": ModelRateSpec(
        1.25, 10.00, 0.10, 1.0, "openai", "2026-11-01", PRICING_CATALOG_SOURCES["openai"], 0.50, 0.50, True
    ),
    "gpt-5-mini": ModelRateSpec(
        0.25, 2.00, 0.10, 1.0, "openai", "2026-11-01", PRICING_CATALOG_SOURCES["openai"], 0.50, 0.50, True
    ),
    "gpt-5-nano": ModelRateSpec(
        0.05, 0.40, 0.10, 1.0, "openai", "2026-11-01", PRICING_CATALOG_SOURCES["openai"], 0.50, 0.50, True
    ),
    "gpt-4.1": ModelRateSpec(
        2.00, 8.00, 0.25, 1.0, "openai", "2026-11-01", PRICING_CATALOG_SOURCES["openai"], 0.50, 1.0, False
    ),
    "gpt-4.1-mini": ModelRateSpec(
        0.40, 1.60, 0.25, 1.0, "openai", "2026-11-01", PRICING_CATALOG_SOURCES["openai"], 0.50, 1.0, False
    ),
    "gpt-4.1-nano": ModelRateSpec(
        0.10, 0.40, 0.25, 1.0, "openai", "2026-11-01", PRICING_CATALOG_SOURCES["openai"], 0.50, 1.0, False
    ),
    "gpt-4o": ModelRateSpec(
        2.50, 10.00, 0.50, 1.0, "openai", "2026-11-01", PRICING_CATALOG_SOURCES["openai"], 0.50, 1.0, False
    ),
    "gpt-4o-mini": ModelRateSpec(
        0.15, 0.60, 0.50, 1.0, "openai", "2026-11-01", PRICING_CATALOG_SOURCES["openai"], 0.50, 1.0, False
    ),
    "o4-mini": ModelRateSpec(
        1.10, 4.40, 0.25, 1.0, "openai", "2026-11-01", PRICING_CATALOG_SOURCES["openai"], 0.50, 0.50, True
    ),
    "o3": ModelRateSpec(
        2.00, 8.00, 0.25, 1.0, "openai", "2026-11-01", PRICING_CATALOG_SOURCES["openai"], 0.50, 0.50, True
    ),
    "o3-mini": ModelRateSpec(
        1.10, 4.40, 0.50, 1.0, "openai", "2026-11-01", PRICING_CATALOG_SOURCES["openai"], 0.50, 1.0, True
    ),
    # Anthropic (prompt cache read = 0.10x input; 5m cache write = 1.25x input; batch = 0.50x)
    "claude-opus-4-6": ModelRateSpec(
        5.00, 25.00, 0.10, 1.25, "anthropic", "2026-11-01", PRICING_CATALOG_SOURCES["anthropic"], 0.50, 1.0, True
    ),
    "claude-sonnet-4-6": ModelRateSpec(
        3.00, 15.00, 0.10, 1.25, "anthropic", "2026-11-01", PRICING_CATALOG_SOURCES["anthropic"], 0.50, 1.0, True
    ),
    "claude-opus-4-5": ModelRateSpec(
        5.00, 25.00, 0.10, 1.25, "anthropic", "2026-11-01", PRICING_CATALOG_SOURCES["anthropic"], 0.50, 1.0, True
    ),
    "claude-opus-4-1": ModelRateSpec(
        15.00, 75.00, 0.10, 1.25, "anthropic", "2026-11-01", PRICING_CATALOG_SOURCES["anthropic"], 0.50, 1.0, True
    ),
    "claude-opus-4": ModelRateSpec(
        15.00, 75.00, 0.10, 1.25, "anthropic", "2026-11-01", PRICING_CATALOG_SOURCES["anthropic"], 0.50, 1.0, True
    ),
    "claude-sonnet-4-5": ModelRateSpec(
        3.00, 15.00, 0.10, 1.25, "anthropic", "2026-11-01", PRICING_CATALOG_SOURCES["anthropic"], 0.50, 1.0, True
    ),
    "claude-sonnet-4": ModelRateSpec(
        3.00, 15.00, 0.10, 1.25, "anthropic", "2026-11-01", PRICING_CATALOG_SOURCES["anthropic"], 0.50, 1.0, True
    ),
    "claude-haiku-4-5": ModelRateSpec(
        1.00, 5.00, 0.10, 1.25, "anthropic", "2026-11-01", PRICING_CATALOG_SOURCES["anthropic"], 0.50, 1.0, False
    ),
    "claude-3.7-sonnet": ModelRateSpec(
        3.00, 15.00, 0.10, 1.25, "anthropic", "2026-11-01", PRICING_CATALOG_SOURCES["anthropic"], 0.50, 1.0, True
    ),
    "claude-3-7-sonnet": ModelRateSpec(
        3.00, 15.00, 0.10, 1.25, "anthropic", "2026-11-01", PRICING_CATALOG_SOURCES["anthropic"], 0.50, 1.0, True
    ),
    "claude-3.5-haiku": ModelRateSpec(
        0.80, 4.00, 0.10, 1.25, "anthropic", "2026-11-01", PRICING_CATALOG_SOURCES["anthropic"], 0.50, 1.0, False
    ),
    "claude-3-5-haiku": ModelRateSpec(
        0.80, 4.00, 0.10, 1.25, "anthropic", "2026-11-01", PRICING_CATALOG_SOURCES["anthropic"], 0.50, 1.0, False
    ),
    # DeepSeek
    "deepseek-chat": ModelRateSpec(
        0.27, 1.10, 0.25, 1.0, "deepseek", "2026-11-01", PRICING_CATALOG_SOURCES["deepseek"], 0.50, 1.0, False
    ),
    "deepseek-reasoner": ModelRateSpec(
        0.55, 2.19, 0.25, 1.0, "deepseek", "2026-11-01", PRICING_CATALOG_SOURCES["deepseek"], 0.50, 1.0, True
    ),
    # Local / Self-hosted defaults (explicit zero API cost)
    "local/llama": ModelRateSpec(
        0.0, 0.0, 1.0, 1.0, "local", PRICING_CATALOG_VERSION, PRICING_CATALOG_SOURCES["local"], 1.0, 1.0, False
    ),
    "local/qwen": ModelRateSpec(
        0.0, 0.0, 1.0, 1.0, "local", PRICING_CATALOG_VERSION, PRICING_CATALOG_SOURCES["local"], 1.0, 1.0, False
    ),
    "ollama/llama": ModelRateSpec(
        0.0, 0.0, 1.0, 1.0, "local", PRICING_CATALOG_VERSION, PRICING_CATALOG_SOURCES["local"], 1.0, 1.0, False
    ),
    "ollama/qwen": ModelRateSpec(
        0.0, 0.0, 1.0, 1.0, "local", PRICING_CATALOG_VERSION, PRICING_CATALOG_SOURCES["local"], 1.0, 1.0, False
    ),
}

MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    name: (spec.input_usd_per_1m, spec.output_usd_per_1m)
    for name, spec in MODEL_RATE_SPECS.items()
}


def register_model_pricing(
    model_name: str,
    input_usd_per_1m: float,
    output_usd_per_1m: float,
    *,
    cached_read_discount: float = 0.25,
    cache_write_multiplier: float = 1.0,
    provider: str = "custom",
    effective_date: str = PRICING_CATALOG_VERSION,
    source_url: str = "",
) -> None:
    """Register or override pricing for a model identifier."""
    if input_usd_per_1m < 0 or output_usd_per_1m < 0:
        raise ValueError("Model token prices cannot be negative.")
    if cached_read_discount < 0 or cache_write_multiplier < 0:
        raise ValueError("Cache multipliers cannot be negative.")
    key = model_name.strip().lower()
    spec = ModelRateSpec(
        input_usd_per_1m=float(input_usd_per_1m),
        output_usd_per_1m=float(output_usd_per_1m),
        cached_read_discount=float(cached_read_discount),
        cache_write_multiplier=float(cache_write_multiplier),
        provider=provider,
        effective_date=effective_date,
        source_url=source_url,
    )
    MODEL_RATE_SPECS[key] = spec
    MODEL_PRICING_PER_1M[key] = (spec.input_usd_per_1m, spec.output_usd_per_1m)


_SNAPSHOT_SUFFIX_RE = re.compile(
    r"^(?:[-_.:/](?:\d{3,}|v\d+|latest|preview|exp|beta|instruct|chat))(?:$|[-_.])"
)


def _prefix_matches(candidate: str, known: str) -> bool:
    if candidate == known:
        return True
    if not candidate.startswith(known):
        return False
    suffix = candidate[len(known) :]
    return bool(_SNAPSHOT_SUFFIX_RE.match(suffix))


def _lookup_spec_exact_or_prefix(model_name: str) -> Optional[ModelRateSpec]:
    key = (model_name or "").strip().lower()
    if key in MODEL_RATE_SPECS:
        return MODEL_RATE_SPECS[key]
    if "/" in key:
        tail = key.split("/", 1)[1]
        if tail in MODEL_RATE_SPECS:
            return MODEL_RATE_SPECS[tail]
        if tail in MODEL_PRICING_PER_1M:
            in_r, out_r = MODEL_PRICING_PER_1M[tail]
            return ModelRateSpec(in_r, out_r)
        key_for_prefix = tail
    else:
        key_for_prefix = key

    if key_for_prefix in MODEL_PRICING_PER_1M:
        in_r, out_r = MODEL_PRICING_PER_1M[key_for_prefix]
        return ModelRateSpec(in_r, out_r)

    for known, spec in sorted(MODEL_RATE_SPECS.items(), key=lambda kv: -len(kv[0])):
        if _prefix_matches(key_for_prefix, known) or _prefix_matches(key, known):
            return spec

    for known, rates in sorted(MODEL_PRICING_PER_1M.items(), key=lambda kv: -len(kv[0])):
        if _prefix_matches(key_for_prefix, known):
            return ModelRateSpec(rates[0], rates[1])

    return None


def resolve_rate_spec(
    model_name: str,
    *,
    unknown_policy: UnknownModelPolicy = "error",
    conservative_rates: Tuple[float, float] = DEFAULT_CONSERVATIVE_RATES,
) -> ModelRateSpec:
    """Resolve ModelRateSpec or apply unknown_policy ('error'|'strict'|'warn_conservative'|'fallback_conservative')."""
    spec = _lookup_spec_exact_or_prefix(model_name)
    if spec is not None:
        return spec

    if unknown_policy in ("warn_conservative", "fallback_conservative"):
        in_c, out_c = float(conservative_rates[0]), float(conservative_rates[1])
        if unknown_policy == "warn_conservative":
            warnings.warn(
                f"Unknown model '{model_name}'; applying conservative fallback rates "
                f"(${in_c}/1M in, ${out_c}/1M out).",
                RuntimeWarning,
                stacklevel=2,
            )
        return ModelRateSpec(
            input_usd_per_1m=in_c,
            output_usd_per_1m=out_c,
            cached_read_discount=1.0,
            cache_write_multiplier=1.0,
            provider="unknown_fallback",
            effective_date=PRICING_CATALOG_VERSION,
            source_url="policy://conservative-fallback",
        )

    raise KeyError(
        f"Unknown model pricing for '{model_name}'. "
        "Register it via register_model_pricing(), pass explicit step cost, "
        "or configure unknown_model_policy='warn_conservative'|'fallback_conservative'."
    )


def resolve_pricing(
    model_name: str,
    *,
    unknown_policy: UnknownModelPolicy = "error",
    conservative_rates: Tuple[float, float] = DEFAULT_CONSERVATIVE_RATES,
) -> Tuple[float, float]:
    """Resolve (input_usd_per_1m, output_usd_per_1m) tuple for a model identifier."""
    spec = resolve_rate_spec(
        model_name,
        unknown_policy=unknown_policy,
        conservative_rates=conservative_rates,
    )
    return (spec.input_usd_per_1m, spec.output_usd_per_1m)


def estimate_cost_usd(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    cached_discount: Optional[float] = None,
    cache_write_tokens: int = 0,
    extra_reasoning_tokens: int = 0,
    *,
    modality: PricingModality = "standard",
    unknown_policy: UnknownModelPolicy = "error",
    conservative_rates: Tuple[float, float] = DEFAULT_CONSERVATIVE_RATES,
) -> float:
    """Estimate USD cost for a single LLM turn using provider-specific cache, reasoning & modality rules."""
    if (
        input_tokens < 0
        or output_tokens < 0
        or cached_input_tokens < 0
        or cache_write_tokens < 0
        or extra_reasoning_tokens < 0
    ):
        raise ValueError("Token counts cannot be negative.")
    spec = resolve_rate_spec(
        model_name,
        unknown_policy=unknown_policy,
        conservative_rates=conservative_rates,
    )
    modality_mult = 1.0
    if modality == "batch":
        modality_mult = spec.batch_discount
    elif modality == "flex":
        modality_mult = spec.flex_discount

    in_rate = spec.input_usd_per_1m * modality_mult
    out_rate = spec.output_usd_per_1m * modality_mult
    discount = spec.cached_read_discount if cached_discount is None else float(cached_discount)

    billable_uncached = max(0, input_tokens - cached_input_tokens - cache_write_tokens)
    billable_output = output_tokens + extra_reasoning_tokens
    cost = (
        (billable_uncached * in_rate)
        + (cached_input_tokens * in_rate * discount)
        + (cache_write_tokens * in_rate * spec.cache_write_multiplier)
        + (billable_output * out_rate)
    ) / 1_000_000.0
    return round(cost, 8)


def get_pricing_catalog_metadata() -> Dict[str, object]:
    """Return versioned catalog metadata including sources, effective dates, and model count."""
    return {
        "catalog_version": PRICING_CATALOG_VERSION,
        "model_count": len(MODEL_RATE_SPECS),
        "sources": dict(PRICING_CATALOG_SOURCES),
    }
