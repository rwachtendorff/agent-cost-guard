"""Build a deterministic MCPB (.mcpb) desktop extension bundle for AgentCostGuard."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_cost_guard import MCP_TOOLS, __version__  # noqa: E402

FIXED_ZIP_TIME = (2026, 11, 29, 0, 0, 0)

ENTRY_SCRIPT = """#!/usr/bin/env python3
\"\"\"MCPB STDIO entrypoint for AgentCostGuard.\"\"\"

from __future__ import annotations

import sys
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from agent_cost_guard.mcp_server import run_mcp_server  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run_mcp_server())
"""


def build_manifest(version: str) -> dict:
    return {
        "manifest_version": "0.3",
        "name": "agent-cost-guard",
        "display_name": "AgentCostGuard MCP Server",
        "version": version,
        "description": (
            "Zero-dep LLM cost estimator, prompt-injection scanner, MCP config auditor, and trace summarizer."
        ),
        "long_description": (
            "AgentCostGuard is a zero-dependency Python 3.9+ MCP server and STDIO circuit-breaker proxy. "
            "It estimates LLM costs across Gemini, OpenAI, and Anthropic models, scans untrusted text for "
            "prompt-injection and secret-exfiltration patterns, audits existing mcpServers configurations for "
            "unprotected stdio servers, and summarizes JSONL audit traces."
        ),
        "author": {
            "name": "Rolando Wachtendorff",
            "email": "rolando@wachtendorff.cl",
            "url": "https://www.wachtendorff.cl",
        },
        "repository": {
            "type": "git",
            "url": "https://github.com/rwachtendorff/agent-cost-guard.git",
        },
        "homepage": "https://rwachtendorff.github.io/agent-cost-guard/",
        "documentation": "https://github.com/rwachtendorff/agent-cost-guard#readme",
        "support": "https://github.com/rwachtendorff/agent-cost-guard/issues",
        "icon": "icon.png",
        "license": "MIT",
        "keywords": ["mcp", "finops", "cost-cap", "guardrails", "prompt-injection", "circuit-breaker"],
        "server": {
            "type": "python",
            "entry_point": "server/main.py",
            "mcp_config": {
                "command": "python3",
                "args": ["${__dirname}/server/main.py"],
                "env": {
                    "PYTHONPATH": "${__dirname}/server",
                },
            },
        },
        "tools": [
            {
                "name": t["name"],
                "description": t["description"],
                **({"title": t["title"]} if "title" in t else {}),
                **({"annotations": t["annotations"]} if "annotations" in t else {}),
            }
            for t in MCP_TOOLS
        ],
        "compatibility": {
            "claude_desktop": ">=0.10.0",
            "platforms": ["darwin", "win32", "linux"],
            "runtimes": {"python": ">=3.9"},
        },
    }


def _add_bytes(zf: zipfile.ZipFile, arcname: str, data: bytes, mode: int = 0o644) -> None:
    info = zipfile.ZipInfo(arcname, date_time=FIXED_ZIP_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = (mode & 0xFFFF) << 16
    zf.writestr(info, data)


def _read_lf_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def build_mcpb(out_path: Path, version: str = __version__) -> tuple[Path, str]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_bytes = (json.dumps(build_manifest(version), indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    icon_path = ROOT / "docs" / "icon.png"
    pkg_dir = ROOT / "agent_cost_guard"

    with zipfile.ZipFile(out_path, "w") as zf:
        _add_bytes(zf, "manifest.json", manifest_bytes)
        if icon_path.exists():
            _add_bytes(zf, "icon.png", icon_path.read_bytes())
        _add_bytes(zf, "server/main.py", ENTRY_SCRIPT.replace("\r\n", "\n").encode("utf-8"), mode=0o755)
        for py_file in sorted(pkg_dir.glob("*.py")):
            _add_bytes(zf, f"server/agent_cost_guard/{py_file.name}", _read_lf_bytes(py_file))
        data_dir = pkg_dir / "data"
        if data_dir.is_dir():
            for data_file in sorted(data_dir.glob("*.json")):
                _add_bytes(zf, f"server/agent_cost_guard/data/{data_file.name}", _read_lf_bytes(data_file))

    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return out_path, digest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build deterministic .mcpb bundle for AgentCostGuard.")
    parser.add_argument(
        "--out",
        default=str(ROOT / "dist" / f"agent-cost-guard-mcp-{__version__}.mcpb"),
        help="Output .mcpb path",
    )
    args = parser.parse_args(argv)
    out, digest = build_mcpb(Path(args.out), version=__version__)
    print(json.dumps({"mcpb_path": str(out), "bytes": out.stat().st_size, "sha256": digest}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
