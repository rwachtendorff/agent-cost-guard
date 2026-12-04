"""Generate a deterministic CycloneDX 1.5 JSON SBOM for AgentCostGuard (zero external dependencies)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_cost_guard import __version__  # noqa: E402


def _read_lf_bytes(path: Path) -> bytes:
    """Read text/code file bytes normalized to LF for cross-platform reproducible builds."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def build_sbom(version: str = __version__) -> dict:
    pkg_dir = ROOT / "agent_cost_guard"
    file_hashes = []
    for py in sorted(pkg_dir.glob("*.py")):
        digest = hashlib.sha256(_read_lf_bytes(py)).hexdigest()
        file_hashes.append(
            {
                "name": f"agent_cost_guard/{py.name}",
                "version": version,
                "type": "file",
                "hashes": [{"alg": "SHA-256", "content": digest}],
            }
        )
    data_dir = pkg_dir / "data"
    if data_dir.is_dir():
        for df in sorted(data_dir.glob("*.json")):
            digest = hashlib.sha256(_read_lf_bytes(df)).hexdigest()
            file_hashes.append(
                {
                    "name": f"agent_cost_guard/data/{df.name}",
                    "version": version,
                    "type": "file",
                    "hashes": [{"alg": "SHA-256", "content": digest}],
                }
            )

    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:00000000-0000-4000-8000-{hashlib.sha256(version.encode()).hexdigest()[:12]}",
        "version": 1,
        "metadata": {
            "component": {
                "type": "library",
                "bom-ref": f"pkg:pypi/agent-cost-guard@{version}",
                "name": "agent-cost-guard",
                "version": version,
                "purl": f"pkg:pypi/agent-cost-guard@{version}",
                "licenses": [{"license": {"id": "MIT"}}],
                "description": (
                    "Zero-dependency Python circuit breaker, preventive FinOps control, and MCP security guardrails."
                ),
            }
        },
        "components": file_hashes,
        "dependencies": [
            {
                "ref": f"pkg:pypi/agent-cost-guard@{version}",
                "dependsOn": [],
            }
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate CycloneDX SBOM JSON.")
    parser.add_argument("--out", default=str(ROOT / "sbom.cdx.json"))
    args = parser.parse_args(argv)
    bom = build_sbom(__version__)
    out = Path(args.out)
    out.write_text(json.dumps(bom, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"sbom_path": str(out), "components": len(bom["components"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
