"""Model token pricing registry (USD per 1M tokens) and cost estimator."""

from __future__ import annotations

from typing import Dict, Tuple

# Prices in USD per 1,000,000 tokens: (input_usd_per_1m, output_usd_per_1m)
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    # Google Gemini
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    # OpenAI
    "gpt-5": (1.25, 10.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "o4-mini": (1.10, 4.40),
    "o3": (2.00, 8.00),
    "o3-mini": (1.10, 4.40),
    # Anthropic
    "claude-opus-4-6": (5.00, 25.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-opus-4-5": (5.00, 25.00),
    "claude-opus-4-1": (15.00, 75.00),
    "claude-opus-4": (15.00, 75.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-3.7-sonnet": (3.00, 15.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-3.5-haiku": (0.80, 4.00),
    "claude-3-5-haiku": (0.80, 4.00),
    # DeepSeek
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
    # Local / Self-hosted defaults
    "local/llama": (0.0, 0.0),
    "local/qwen": (0.0, 0.0),
}


def register_model_pricing(
    model_name: str,
    input_usd_per_1m: float,
    output_usd_per_1m: float,
) -> None:
    """Register or override pricing for a model identifier."""
    if input_usd_per_1m < 0 or output_usd_per_1m < 0:
        raise ValueError("Model token prices cannot be negative.")
    MODEL_PRICING_PER_1M[model_name.strip().lower()] = (
        float(input_usd_per_1m),
        float(output_usd_per_1m),
    )


def resolve_pricing(model_name: str) -> Tuple[float, float]:
    """Resolve pricing by exact match or prefix match; fallback to (0.0, 0.0) if unknown local."""
    key = (model_name or "").strip().lower()
    if "/" in key and key not in MODEL_PRICING_PER_1M:
        # Handle provider-prefixed names like "openai/gpt-4o-mini" or "google/gemini-2.5-flash"
        tail = key.split("/", 1)[1]
        if tail in MODEL_PRICING_PER_1M:
            return MODEL_PRICING_PER_1M[tail]
        key = tail
    if key in MODEL_PRICING_PER_1M:
        return MODEL_PRICING_PER_1M[key]
    for known, rates in sorted(MODEL_PRICING_PER_1M.items(), key=lambda kv: -len(kv[0])):
        if key.startswith(known):
            return rates
    raise KeyError(
        f"Unknown model pricing for '{model_name}'. "
        "Register it via register_model_pricing() or pass explicit step cost."
    )


def estimate_cost_usd(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    cached_discount: float = 0.25,
) -> float:
    """Estimate USD cost for a single LLM turn."""
    if input_tokens < 0 or output_tokens < 0 or cached_input_tokens < 0:
        raise ValueError("Token counts cannot be negative.")
    in_rate, out_rate = resolve_pricing(model_name)
    billable_uncached = max(0, input_tokens - cached_input_tokens)
    cost = (
        (billable_uncached * in_rate)
        + (cached_input_tokens * in_rate * cached_discount)
        + (output_tokens * out_rate)
    ) / 1_000_000.0
    return round(cost, 8)
