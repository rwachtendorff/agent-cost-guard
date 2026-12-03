# Architecture & Defense-in-Depth Security (`v0.7.0`)

## 1. Runtime Architecture

`agent-cost-guard` executes 100% locally with **zero third-party runtime dependencies** (`dependencies = []`), avoiding network-proxy latency and minimizing supply-chain attack surface.

### Execution Layers
1. **Transactional FinOps Ledger (`guard.py` + `pricing.py` + `adapters.py`):**
   - **Preventive Control (`reserve_budget` -> provider call -> `commit_reservation` / `release_reservation`):** Reserves worst-case USD, token, step, and concurrency capacity *before* dispatching the API request. Reconciles against provider usage once the response returns.
   - **Multi-Agent Concurrency (`SharedBudgetPool`):** Thread-safe (`RLock`) and cross-process atomic via **SQLite WAL** (`BEGIN IMMEDIATE`) across `org_id`, `project_id`, `agent_id`, and `session_id`.
   - **Cost Attribution & Deduplication:** Explicitly tags `StepRecord.cost_source` (`provider_usage`, `explicit`, `mcp_traffic_estimate`, `hook_audit_only`, `unbilled`) and deduplicates repeated deliveries by `event_id` (`response.id`).
   - **Bounded Memory:** `SessionGuard.history` and `_ledger` use fixed-capacity `deque` buffers (`max_history_records`) while maintaining exact `O(1)` cumulative totals and streaming HTML report generation.

2. **Loop, Cycle & Stagnation Circuit Breaker (`guard.py`):**
   - Exact consecutive identical tool+args detection (`repeat_tool_threshold`).
   - Periodic cycle detection for periods `2..max_cycle_period` (e.g., `A -> B -> A -> B` and `A -> B -> C -> A -> B -> C`).
   - Quasi-identical retry detection ignoring volatile argument keys (`timestamp`, `nonce`, `attempt`, `retry`, `cursor`).
   - Sliding-window tool frequency storm detection (`tool_frequency_window` / `max_same_tool_in_window`).
   - Lack-of-progress detection via consecutive identical tool outcomes/errors (`report_tool_outcome`).

3. **Defense-in-Depth Security Engine (`security.py` + `mcp_proxy.py` + `claude_hooks.py`):**
   - **De-obfuscation:** Invisible/zero-width Unicode stripping, `NFKC` normalization, and bounded Base64/Hex/URL decoding before inspection.
   - **Scoped Authorization (`PolicyRule`):** Glob-based allow/deny lists scoped by `org`, `agent`, `session`, `model`, and `tool`.
   - **MCP Runtime Protection (`MCPStdioProxy`):** Reserves in-flight capacity for simultaneous `tools/call` requests, inspects `tools/list` via SHA-256 pinning (`ToolCatalogVerifier`) against tool poisoning and rug-pulls, checks arguments pre-dispatch, and preserves incurred traffic tokens when blocking unsafe outputs.
   - **Lock-Protected Claude Code Hooks (`claude_hooks.py`):** Uses `fcntl.flock` inter-process locking and `shlex.quote` command construction.

---

## 2. Explicit Security Classification & Guarantees

| Control / Capability | Classification | Verifiable Guarantee / Scope Limit |
|---|---|---|
| `reserve_budget()` + `SharedBudgetPool` (SQLite WAL) | **Deterministic** | **Verifiable pre-call guarantee:** Prevents starting calls whose worst-case estimate exceeds remaining cap, even across concurrent threads/processes. |
| `record_turn()` / `record_llm_response()` | **Post-hoc accounting** | **No pre-spend guarantee:** Provider already executed and billed the turn; accounts incurred spend accurately (even on subsequent tool block) and halts *next* turns. |
| `claude-hook --max-usd` (`PreToolUse`) | **Reactive gate** | Evaluates cumulative spend in `transcript_path` before authorizing the *next* tool call. Cannot abort an in-flight LLM response before provider billing. |
| `MCPStdioProxy` simultaneous `tools/call` | **Deterministic** | Reserves `step_count + in_flight` and concurrency cap before forwarding to child MCP server. |
| `blocked_tools` / `allowed_tools` / `PolicyRule` | **Deterministic** | Exact glob enforcement (`fnmatchcase`) before tool execution. |
| `ToolCatalogVerifier` (`tools/list` SHA-256) | **Deterministic** | Detects any mid-session schema/description mutation (rug-pull) via cryptographic hash mismatch. |
| `detect_secrets_and_pii` / `redact_sensitive_data` | **Deterministic** | Exact regex + Luhn checksum validation for API keys, PEM keys, DB URIs, JWTs, emails, and payment cards. |
| `scan_text_security` (prompt injection) | **Heuristic** | Weighted multi-signal scoring + de-obfuscation in `block`/`warn`/`observe` modes. Reduces risk significantly; cannot guarantee 100% detection of novel semantic attacks. |

---

## 3. Standards Alignment

- **OWASP Top 10 for LLM Applications:**
  - *LLM01 (Prompt Injection):* Unicode/encoding normalization + weighted multi-signal scanner + `PostToolUse` / MCP response inspection.
  - *LLM02 (Sensitive Information Disclosure):* Core secret/PII scanner, `redact_logs`, and tool-argument leak prevention.
  - *LLM06 (Excessive Agency):* Glob allowlists/denylists, scoped `PolicyRule`s, path-traversal blocking, and loop circuit breakers.
  - *LLM10 (Unbounded Consumption):* Preventive budget reservation, concurrency caps, token/step/USD caps, and shared multi-agent pools.
- **NIST AI RMF (Govern / Map / Measure / Manage):** Traceable `LedgerEntry` + JSONL audit logs, `observe`/`warn`/`block` rollout modes, and versioned pricing catalog metadata.
- **MCP Security Guidelines:** `tools/list` SHA-256 pinning, pre-dispatch argument validation, in-flight capacity reservation, and zero-network local execution.
