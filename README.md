# AgentCostGuard (`agent-cost-guard`)

[![CI](https://github.com/rwachtendorff/agent-cost-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/rwachtendorff/agent-cost-guard/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/agent-cost-guard.svg)](https://pypi.org/project/agent-cost-guard/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![AgentCostGuard tested by AgentTested. Grade A, score 8 of 10.](https://agenttested.ai/badge/agent-cost-guard.svg)](https://agenttested.ai/tools/agent-cost-guard)
[![Glama MCP server](https://glama.ai/mcp/servers/@rwachtendorff/agent-cost-guard/badges/score.svg)](https://glama.ai/mcp/servers/@rwachtendorff/agent-cost-guard)
[![agent-cost-guard on otra.city](https://otra.city/badge/agent-cost-guard.svg)](https://otra.city/s/agent-cost-guard)
[![Listed on chen.media/mcp](https://chen.media/mcp/badge/github-rwachtendorff-agent-cost-guard.svg)](https://chen.media/mcp/github-rwachtendorff-agent-cost-guard)
[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-rwachtendorff-agent-cost-guard-d93e865f/badge.svg)](https://tensorblock.co/mcp/servers/github-rwachtendorff-agent-cost-guard-d93e865f)
[![Listed on MCP Harbor](https://mcpharbor.app/badge/rwachtendorff-agent-cost-guard.svg)](https://mcpharbor.app/tools/rwachtendorff-agent-cost-guard/)

Find us on the [Chen Media MCP Directory](https://chen.media/mcp)

**Zero-dependency Python circuit breaker for autonomous AI agents & MCP tool loops.**

Stops runaway token bills, infinite `tool_call` loops, ping-pong oscillations (`A -> B -> A -> B`), and common prompt-injection/secret-exfiltration patterns before they drain your API budget.

- **Install (PyPI):** `pip install agent-cost-guard` (or zero-install via `uvx agent-cost-guard mcp-server`)
- **Container (Zero Python):** `docker run -i --rm ghcr.io/rwachtendorff/agent-cost-guard:0.7.2`
- **1-Click Claude Desktop Extension (`.mcpb`):** https://github.com/rwachtendorff/agent-cost-guard/releases/download/v0.7.2/agent-cost-guard-mcp-0.7.2.mcpb
- **1-Second Health Check (`doctor`):** `agent-cost-guard doctor` (audits MCP configs, Claude Code hooks, and past session loops)
- **Claude Code Plugin, Live USD Hooks & Session Audit:** `.claude-plugin/plugin.json` + `agent-cost-guard install-hooks .claude/settings.json --max-usd 2.50 --write --backup` + `agent-cost-guard scan-sessions`
- **Live Project Page & Interactive Simulator:** https://rwachtendorff.github.io/agent-cost-guard/
- **Live HTML Audit Demo:** https://rwachtendorff.github.io/agent-cost-guard/demo-report.html
- **Architecture & Security Guarantees:** [`docs/ARCHITECTURE_AND_SECURITY.md`](docs/ARCHITECTURE_AND_SECURITY.md) | [`SECURITY.md`](SECURITY.md) | [`sbom.cdx.json`](sbom.cdx.json)
- **Competitive Matrix & Tiers:** [`docs/COMPETITIVE_AND_TIERS.md`](docs/COMPETITIVE_AND_TIERS.md)
- **Pro Production Policy & Fleet Pack ($7 USD — Instant Download):** https://buy.polar.sh/polar_cl_ZcYrA1lG05t5z2dNPlja5Uobw6wU0fqY9lv6Z2zhU5X

## Why this exists
Most agent frameworks make it easy to start a tool loop, and surprisingly easy to wake up to a $40–$200 surprise bill because an agent retried the same failing call 35 times.

`agent-cost-guard` runs purely on Python 3.9+ standard library (zero external dependencies, zero telemetry, 100% local) and gives you:

- **Preventive Budget Ledger & Multi-Agent Pools (`reserve_budget` / `SharedBudgetPool`):** Reserves worst-case USD, token, step, and concurrency capacity *before* dispatching provider calls, reconciles actual spend afterward, and coordinates concurrent threads/processes atomically via **SQLite WAL** (`BEGIN IMMEDIATE`).
- **Explicit Cost Attribution & Deduplication:** Separates `provider_usage` vs `mcp_traffic_estimate` vs `unbilled` transport, preserves already-incurred spend when a subsequent tool/output is blocked, and deduplicates repeated deliveries by `event_id`.
- **Versioned Provider-Aware Pricing Catalog (`2026-12-03`):** Externalized in `agent_cost_guard/data/pricing_catalog.json` with differentiated cache read/write multipliers (Anthropic `0.10x`/`1.25x`, Gemini 2.5 `0.10x` + `thoughts_token_count`, OpenAI `0.05x–0.50x` + `reasoning_tokens`), `standard`/`batch`/`flex` modalities, and configurable policies for unknown models (`error`, `strict`, `warn_conservative`, `fallback_conservative`).
- **Multi-Pattern Loop & Stagnation Detection (`LoopDetectedError`):** Identical consecutive repeats, `K`-step cycles (`A->B->C->A->B->C`), quasi-identical retries (ignoring volatile keys like `timestamp`/`attempt`), sliding-window tool storms, and repeated-outcome lack-of-progress detection.
- **Defense-in-Depth Security Engine (`security.py`):** Invisible Unicode & `NFKC` normalization, Base64/Hex/URL de-obfuscation, weighted prompt-injection scoring (`block` / `warn` / `observe` modes), deterministic secret & Luhn-validated PII detection/redaction, scoped `PolicyRule` authorization, and MCP `tools/list` SHA-256 pinning (`ToolCatalogVerifier`) against tool poisoning and rug-pulls.
- **MCP STDIO Circuit-Breaker Proxy (`agent-cost-guard mcp-proxy`):** Reserves in-flight capacity for simultaneous `tools/call` requests, inspects `tools/list`, scans arguments & outputs, and enforces token/USD/concurrency caps.
- **Native MCP Server (`agent-cost-guard mcp-server`):** 5 tools, 2 resources, and 2 guided prompts over JSON-RPC 2.0 stdio (plus `Dockerfile` & `.mcpb`).
- **Lock-Protected Claude Code Hooks & Session Audit (`install-hooks` / `scan-sessions` / `doctor`):** `fcntl.flock` inter-process locking, live `--max-usd` transcript evaluation, and retrospective ROI audits.

> **Important Scope Boundary:** Strict pre-spend budget guarantees apply only when `reserve_budget()` / `guarded_llm_call()` or the MCP proxy intercepts requests *before* dispatching to the provider. Post-hoc hooks/adapters (`record_llm_response`, `claude-hook --max-usd`) account incurred spend accurately and halt *subsequent* calls, but cannot cancel an already-billed upstream API turn.

## Measured Benchmark (`examples/benchmark_loop.py`)

| Scenario | Model | Unprotected Cost | Guarded Cost | Blocked At | Cost Reduction |
|---|---|---:|---:|---:|---:|
| Identical retry loop (40 steps) | `claude-3.7-sonnet` | $3.9240 (1,240,800 tok) | $0.1332 (37,680 tok, incl. step 4 incurred) | Step 4 (`LoopDetectedError`) | **96.61%** |
| Ping-pong oscillation `A <-> B` (30 steps) | `gpt-4o` | $1.5353 (579,900 tok) | $0.1451 (51,180 tok, incl. step 6 incurred) | Step 6 (`LoopDetectedError`) | **90.55%** |

Measured overhead across 1,000 turns (with full transactional ledger & security normalization): **~96.2 µs (< 0.1 ms) per turn**.

## Quick Start

```python
from agent_cost_guard import GuardConfig, GuardError, SessionGuard

guard = SessionGuard(
    session_id="research-run-01",
    config=GuardConfig(
        max_cost_usd=0.50,
        max_total_tokens=120_000,
        max_steps=25,
        repeat_tool_threshold=3,
        oscillation_window=6,
        blocked_tools=("drop_database",),
        jsonl_log_path="traces/agent_run.jsonl",
    ),
)

try:
    for step in guard.guard_loop():
        # Call your LLM + tool here, then record the turn:
        guard.record_turn(
            model="gemini-2.5-flash",
            input_tokens=1400,
            output_tokens=320,
            tool_name="web_fetch",
            tool_args={"url": "https://example.com"},
            untrusted_text="clean page output",
        )
        break
except GuardError as exc:
    print("Circuit breaker triggered:", exc)

print(guard.summary())
```

### Zero-Dep SDK Response Adapter (OpenAI / Anthropic / Gemini)
Pass raw SDK response objects or API JSON dicts directly to `record_llm_response()`—no extra dependencies required:

```python
# Works out of the box with OpenAI, Anthropic, or Google Gemini SDK responses:
guard.record_llm_response(
    response,
    model="gemini-2.5-flash",  # optional if response.model is present
    tool_name="web_fetch",
    tool_args={"url": "https://example.com"},
)
```

## CLI Demo, MCP STDIO Proxy, Benchmark & HTML Report

```bash
# Wrap ANY stdio MCP server (Claude Desktop, Cursor, Windsurf, Hermes):
agent-cost-guard mcp-proxy --repeat-limit 3 --blocked-tools drop_table --log mcp.jsonl -- npx -y @modelcontextprotocol/server-filesystem .

# Run AgentCostGuard's own native MCP stdio server (5 diagnostic & FinOps tools):
agent-cost-guard mcp-server

# Audit past Claude Code sessions (~/.claude/projects) for runaway loops & savings:
agent-cost-guard doctor
agent-cost-guard scan-sessions --html claude_audit.html

# Quick CLI cost estimate or list all 50 built-in 2026 model rates:
agent-cost-guard estimate gpt-5 --input-tokens 50000 --output-tokens 5000
agent-cost-guard estimate --list-models

# Auto-discover & audit existing Claude / Cursor / Windsurf / VS Code MCP configs:
agent-cost-guard audit
agent-cost-guard wrap-config --discover --repeat-limit 3 --log-dir ./mcp_traces

# Protect Claude Code built-in tools via PreToolUse & PostToolUse hooks (with optional live $2.50 cap):
agent-cost-guard install-hooks .claude/settings.json --max-usd 2.50 --write --backup

python3 examples/benchmark_loop.py
python3 examples/mcp_and_llm_quickstart.py
python3 -m agent_cost_guard.cli demo --log demo_trace.jsonl --html demo_report.html
python3 -m agent_cost_guard.cli report demo_trace.jsonl --out audit.html
```

Drop-in `claude_desktop_config.json` / Cursor `mcp.json` snippet:

```json
{
  "mcpServers": {
    "filesystem-guarded": {
      "command": "agent-cost-guard",
      "args": ["mcp-proxy", "--repeat-limit", "3", "--log", "mcp_trace.jsonl", "--", "npx", "-y", "@modelcontextprotocol/server-filesystem", "."]
    }
  }
}
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## Pro Production Policy & Fleet Pack ($7 USD)

The core library above is MIT-licensed and free forever. If you want production-ready presets, multi-agent fleet orchestration, and plug-and-play integration assets:

- **5 pre-tuned JSON policy profiles** (`Gemini 2.5`, `GPT-4o/4.1`, `Claude 3.7/4`, `claude_code_strict`, local Ollama)
- **Multi-agent Fleet Orchestrator (`MultiAgentFleetGuard` in `enterprise_policies.py`):** shared SQLite-WAL budget pools + scoped `PolicyRule`s + executive FinOps Markdown summary reports
- **Drop-in sync & async MCP tool-wrapper middleware** (`MCPToolGuardMiddleware` in `mcp_wrapper_middleware.py`) with automatic turn accounting
- **Extended 15-vector prompt-injection & secret-exfiltration test suite**
- **Zero-dep PII & Secret Redactor** (`redact_secrets` / `redact_record`) for safe JSONL audit sharing
- **Claude Desktop, Cursor & Windsurf MCP templates** + live `claude_statusline.py` HUD + **FinOps Threshold Playbook** + direct email support

**Get instant access ($7 USD one-time via Polar):** https://buy.polar.sh/polar_cl_ZcYrA1lG05t5z2dNPlja5Uobw6wU0fqY9lv6Z2zhU5X  
*(Instant automated download of `agent-cost-guard-pro-v0.7.1.zip` immediately after checkout — verified SHA-256 `08594588ea8a5f763bd63218f57d2718eb0111283924a16fa14d6ad5e7e7e35f`.)*

### Beta Case Study Exchange (First 5 Real-World Users)
Ran `agent-cost-guard scan-sessions --html audit.html` or `reserve_budget()` on real agent runs and caught measurable loop waste? Email anonymized savings numbers or feedback to `rolando@wachtendorff.cl` (or open a GitHub issue) — the first 5 builders get the **Pro Pack ($7)** free in exchange for an anonymized case study.

<!-- mcp-name: io.github.rwachtendorff/agent-cost-guard -->
