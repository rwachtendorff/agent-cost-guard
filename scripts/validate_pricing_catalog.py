"""Validate externalized pricing_catalog.json schema, official sources, and invariants."""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_cost_guard.pricing import load_pricing_catalog  # noqa: E402


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> int:
    catalog_path = ROOT / "agent_cost_guard" / "data" / "pricing_catalog.json"
    version, validated_at, sources, specs = load_pricing_catalog(catalog_path)
    _require(version >= "2026-12-01", f"Stale pricing catalog version: {version}")
    _require(bool(validated_at), "Missing validated_at_utc")
    _require(len(specs) > 0, "Pricing catalog must contain at least one model")
    for prov in ("openai", "anthropic", "gemini", "deepseek"):
        _require(prov in sources and sources[prov].startswith("https://"), f"Missing source for {prov}")
    for name, spec in specs.items():
        if spec.provider != "local":
            _require(spec.source_url.startswith("https://"), f"{name} missing HTTPS source_url")
        _require(bool(spec.effective_date), f"{name} missing effective_date")
        _require(0.0 <= spec.cached_read_discount <= 1.0, f"{name} invalid cached_read_discount")
        _require(0.0 <= spec.batch_discount <= 1.0, f"{name} invalid batch_discount")
        _require(0.0 <= spec.flex_discount <= 1.0, f"{name} invalid flex_discount")
    print(
        json.dumps(
            {
                "status": "ok",
                "catalog_version": version,
                "validated_at_utc": validated_at,
                "models_validated": len(specs),
                "providers": sorted({s.provider for s in specs.values()}),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
