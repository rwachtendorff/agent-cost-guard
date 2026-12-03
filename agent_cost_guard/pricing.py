"""Externalized, versioned LLM token pricing registry loaded from data/pricing_catalog.json."""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

UnknownModelPolicy = Literal[
    "error",
    "strict",
    "warn_conservative",
    "fallback_conservative",
]
PricingModality = Literal["standard", "batch", "flex"]

DEFAULT_CONSERVATIVE_RATES: Tuple[float, float] = (15.00, 75.00)

_CATALOG_PATH = Path(__file__).resolve().parent / "data" / "pricing_catalog.json"


@dataclass(frozen=True)
class ModelRateSpec:
    input_usd_per_1m: float
    output_usd_per_1m: float
    cached_read_discount: float = 0.25
    cache_write_multiplier: float = 1.0
    provider: str = "unknown"
    effective_date: str = ""
    source_url: str = ""
    batch_discount: float = 0.50
    flex_discount: float = 1.0
    supports_reasoning: bool = False


def load_pricing_catalog(
    catalog_path: Optional[str | Path] = None,
) -> Tuple[str, str, Dict[str, str], Dict[str, ModelRateSpec]]:
    """Load and validate the externalized JSON pricing catalog."""
    target = Path(catalog_path) if catalog_path is not None else _CATALOG_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), dict):
        raise ValueError(f"Invalid pricing catalog JSON at {target}")

    version = str(raw.get("catalog_version") or "unknown")
    validated_at = str(raw.get("validated_at_utc") or "")
    sources = {str(k): str(v) for k, v in (raw.get("sources") or {}).items()}
    specs: Dict[str, ModelRateSpec] = {}
    for model_name, entry in raw["models"].items():
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid model spec for '{model_name}' in {target}")
        in_r = float(entry["input_usd_per_1m"])
        out_r = float(entry["output_usd_per_1m"])
        c_disc = float(entry.get("cached_read_discount", 0.25))
        c_write = float(entry.get("cache_write_multiplier", 1.0))
        b_disc = float(entry.get("batch_discount", 0.50))
        f_disc = float(entry.get("flex_discount", 1.0))
        if in_r < 0 or out_r < 0 or c_disc < 0 or c_write < 0 or b_disc < 0 or f_disc < 0:
            raise ValueError(f"Negative pricing parameter for '{model_name}' in {target}")
        specs[str(model_name).strip().lower()] = ModelRateSpec(
            input_usd_per_1m=in_r,
            output_usd_per_1m=out_r,
            cached_read_discount=c_disc,
            cache_write_multiplier=c_write,
            provider=str(entry.get("provider") or "unknown"),
            effective_date=str(entry.get("effective_date") or version),
            source_url=str(entry.get("source_url") or sources.get(str(entry.get("provider") or ""), "")),
            batch_discount=b_disc,
            flex_discount=f_disc,
            supports_reasoning=bool(entry.get("supports_reasoning", False)),
        )
    return version, validated_at, sources, specs


(
    PRICING_CATALOG_VERSION,
    PRICING_VALIDATED_AT_UTC,
    PRICING_CATALOG_SOURCES,
    MODEL_RATE_SPECS,
) = load_pricing_catalog()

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
    """Return versioned catalog metadata including sources, validation timestamp, and model count."""
    return {
        "catalog_version": PRICING_CATALOG_VERSION,
        "validated_at_utc": PRICING_VALIDATED_AT_UTC,
        "model_count": len(MODEL_RATE_SPECS),
        "sources": dict(PRICING_CATALOG_SOURCES),
    }
