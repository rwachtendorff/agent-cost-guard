# Security Policy

## Scope & Security Architecture

`agent-cost-guard` is designed with **zero runtime third-party dependencies** to minimize supply-chain exposure. Its runtime engine distinguishes explicitly between:

1. **Deterministic Controls (Verifiable Guarantees when in request path):**
   - Pre-call preventive budget reservation (`SessionGuard.reserve_budget()` / `guarded_llm_call()`) and cross-process atomic enforcement via SQLite WAL (`SharedBudgetPool`).
   - Exact & glob-based tool authorization (`blocked_tools`, `allowed_tools`, scoped `PolicyRule`s).
   - SHA-256 pinning of MCP `tools/list` definitions (`ToolCatalogVerifier`) to detect mid-session tool poisoning or rug-pull mutations.
   - Deterministic credential/secret & Luhn-validated payment-card detection and log redaction (`redact_sensitive_data()`).
   - Path-traversal & secret-leakage checks on tool arguments (`check_tool_arguments_safety()`).

2. **Heuristic Detection (Defense-in-Depth):**
   - Unicode normalization (zero-width stripping, NFKC), URL/Base64/Hex de-obfuscation, and weighted multi-signal scoring (`scan_text_security()`) for indirect prompt injection and jailbreak attempts.
   - Heuristic scanners reduce risk substantially and operate in configurable `block`, `warn`, or `observe` modes, but no regex/heuristic layer can guarantee 100% detection of novel semantic attacks.

3. **Explicit Execution Boundaries:**
   - **Preventive hard caps** apply only when callers invoke `reserve_budget()` / `guarded_llm_call()` *before* dispatching the provider API call.
   - **Post-hoc / hook-based limits** (e.g., `record_llm_response()` or Claude Code `PreToolUse` reading `transcript_path`) account accurately for incurred spend and block *subsequent* turns/tools, but cannot retroactively cancel an LLM call already billed by the upstream provider.

## Supply-Chain Integrity

- Zero runtime PyPI dependencies (`dependencies = []`).
- Deterministic `.mcpb` builds (`scripts/build_mcpb.py`) with published SHA-256 checksums.
- CycloneDX 1.5 SBOM generated via `scripts/generate_sbom.py` (`sbom.cdx.json`).
- PyPI Trusted Publishing (OIDC) and Official MCP Registry GitHub OIDC provenance.

## Reporting a Vulnerability

Please report security issues privately to `rolando@wachtendorff.cl` with `[SECURITY] agent-cost-guard` in the subject line. We aim to acknowledge reports within 48 hours and publish remediation advisories promptly.
