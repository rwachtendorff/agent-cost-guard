# Competitive Intelligence, Product Tiers & Go-To-Market

## 1. Objective Competitive Matrix (December 2026)

| Dimension | **AgentCostGuard v0.7.1** | **LiteLLM Proxy** | **Langfuse** | **Lakera / Check Point** | **Invariant MCP-Scan** | **Lasso MCP Gateway** |
|---|---|---|---|---|---|---|
| **Primary Category** | Agent FinOps + Loop Breaker + MCP Runtime Guard | LLM API Gateway & Virtual Keys | LLM Observability & Evals | Prompt/Content Security API | MCP Config Scanner & Local Proxy | Open-Source MCP Security Gateway |
| **Deployment Shape** | Embedded Python stdlib + Local MCP STDIO Proxy + Hooks (0 infra) | Self-hosted Python/DB/Redis server | Self-hosted Docker/ClickHouse or Cloud | SaaS API or Enterprise VPC | Local CLI / Proxy + Cloud | Self-hosted Gateway |
| **Runtime Dependencies** | **0 (Python stdlib only)** | Heavy (FastAPI, Prisma/Postgres, Redis) | Heavy (Postgres, ClickHouse, Redis) | External HTTPS API call | Python CLI + dependencies | Docker / Node / Python |
| **Overhead per Check** | **< 0.1 ms (~96 µs)** (local) | ~5–30 ms (HTTP proxy) | Async (outside request path) | ~30–120 ms (API roundtrip) | Local proxy ms-range | Gateway ms-range |
| **Preventive Budget Caps** | **Yes** (`reserve_budget` + SQLite WAL pool) | **Yes** (per key/team/org) | No (alerts only; no blocking) | No | No | No |
| **Multi-Pattern Loop / Stagnation Breaker** | **Yes** (identical, K-cycles, quasi-loops, tool storms, no-progress) | No | No | No | Partial (flow rules) | No |
| **MCP Tool Poisoning & Rug-Pull Pinning** | **Yes** (SHA-256 `tools/list` + arg/output inspection) | Partial (MCP gateway hooks) | No | Content scan only | **Yes** (reference tool) | Content scan |
| **Claude Code Live Hooks + Session Audit** | **Yes** (`install-hooks --max-usd` + `scan-sessions`) | Via gateway routing | Via OTel/SDK tracing | No native hook | Config scan | No |
| **Entry Price** | **MIT $0** / Pro Pack $7 | MIT $0 / Enterprise custom | MIT $0 / Cloud $29–$2,499/mo | Enterprise sales | OSS + Cloud | MIT $0 |

### Differentiated Value Proposition
Competitors force teams to choose between **heavy HTTP gateways** (LiteLLM), **passive observability** (Langfuse), or **security-only scanners without FinOps enforcement** (Lakera/Invariant). **AgentCostGuard** uniquely unifies:
1. **Zero-dependency embedded FinOps + MCP/Hook enforcement** running in **~96 µs (< 0.1 ms)** without deploying Postgres, Redis, or external proxies.
2. **Loop & Stagnation Circuit Breaking** (catching multi-step cycles and volatile-arg retries that bypass simple dollar caps until significant spend is wasted).
3. **One-command retrospective proof of ROI** (`agent-cost-guard scan-sessions` quantifies real wasted spend in historical Claude Code logs in <1 second).

---

## 2. Evolutionary 3-Tier Product Architecture

### Tier 1 — Community (MIT Open Source, $0 Forever)
- Full `SessionGuard` core, preventive `reserve_budget()` / `commit_reservation()`, local `SharedBudgetPool`, loop/cycle/stagnation detectors.
- Provider-accurate pricing catalog (`MODEL_RATE_SPECS`) and zero-dep SDK adapters (OpenAI, Anthropic, Gemini, DeepSeek, Ollama).
- Native MCP Server (5 tools, 2 resources, 2 prompts), MCP STDIO Circuit-Breaker Proxy, `.mcpb` desktop extension, and `doctor` / `scan-sessions` / `install-hooks`.

### Tier 2 — Professional (Commercial Pack — Currently $7 one-time -> Target $19–$29/seat or pack)
- Pre-tuned production JSON policy profiles (`Gemini 2.5`, `GPT-4o/5`, `Claude 4/4.5/4.6`, `claude_code_strict`, `local_ollama`).
- Drop-in sync/async `MCPToolGuardMiddleware` with argument pre-checks & automatic turn accounting.
- Multi-agent FinOps policy builder & executive audit summary templates (`enterprise_policies.py`).
- Extended adversarial/exfiltration test vectors, live `claude_statusline.py` HUD, and FinOps Threshold Playbook.

### Tier 3 — Enterprise (Roadmap — Validated Before Heavy Infra Spend)
- Centralized policy & budget administration across organizations, projects, teams, and agent fleets.
- RBAC & signed policy bundles, immutable SIEM/OTLP audit exports (Splunk, Datadog, Sentinel), webhook/Slack/Teams real-time budget alerts.
- Private deployment packages (containerized control plane / air-gapped registry mirror) built **only after** validating demand with the first paying Professional customers.

---

## 3. Commercial Strategy (Zero-Waste Validation -> First 5 Paying Customers)

Directory listings drive discovery, **not revenue**. Revenue execution focuses on:
1. **Target ICP (Ideal Customer Profile):**
   - Solo AI automation builders, indie SaaS founders, and small engineering teams running **Claude Code, Cursor, or custom Python/MCP agents** who have already experienced a surprise $20–$200 token spike or runaway loop.
2. **5-Minute Activation Wedge:**
   - Run `pip install agent-cost-guard && agent-cost-guard doctor` -> immediately reveals unprotected stdio MCP servers and quantifies historical loop waste via `scan-sessions`.
3. **Conversion Funnel (Free -> Paid Pro Pack):**
   - Users hitting `ACTION_NEEDED` in `doctor` or wanting ready-made `claude_code_strict` / `MCPToolGuardMiddleware` + multi-agent executive summaries convert directly via the automated Polar checkout (`https://buy.polar.sh/polar_cl_ZcYrA1lG05t5z2dNPlja5Uobw6wU0fqY9lv6Z2zhU5X` -> instant automated download of `agent-cost-guard-pro-v0.7.1.zip`).
4. **Validation Discipline:**
   - Track real active installations, GitHub clones/stars, direct user feedback interviews, and **actual paid transactions** separately from bot/crawler downloads or directory submissions.
