"""agent_cost_guard: Zero-dependency cost caps, loop detection, and security guardrails for AI agents."""

from ._version import __version__
from .adapters import ExtractedUsage, extract_usage_from_response
from .claude_hooks import (
    evaluate_claude_hook_event,
    install_claude_hooks_config,
    run_claude_hook_cli,
)
from .config_wrap import (
    audit_mcp_servers_config,
    discover_mcp_config_paths,
    wrap_mcp_servers_config,
)
from .guard import (
    BudgetExceededError,
    BudgetReservation,
    CostSource,
    GuardConfig,
    GuardError,
    LedgerEntry,
    LoopDetectedError,
    PolicyViolationError,
    SessionGuard,
    SharedBudgetPool,
    StepRecord,
)
from .integrations import AgentLifecycleHook, guarded_llm_call
from .mcp_proxy import MCPStdioProxy, run_mcp_stdio_proxy
from .mcp_server import (
    MCP_PROMPTS,
    MCP_RESOURCES,
    MCP_TOOLS,
    call_mcp_tool,
    handle_mcp_server_message,
    run_mcp_server,
)
from .pricing import (
    MODEL_PRICING_PER_1M,
    MODEL_RATE_SPECS,
    PRICING_CATALOG_SOURCES,
    PRICING_CATALOG_VERSION,
    ModelRateSpec,
    estimate_cost_usd,
    get_pricing_catalog_metadata,
    register_model_pricing,
    resolve_rate_spec,
)
from .report_html import generate_html_report, iter_jsonl_records, load_jsonl_records
from .security import (
    PolicyRule,
    SecurityScanResult,
    ToolCatalogVerifier,
    authorize_tool_call,
    detect_secrets_and_pii,
    normalize_untrusted_text,
    redact_sensitive_data,
    redact_trace_record,
    scan_text_security,
)
from .session_scan import (
    compute_transcript_spend_usd,
    discover_claude_session_files,
    scan_claude_sessions,
    scan_session_jsonl,
)

__all__ = [
    "AgentLifecycleHook",
    "BudgetExceededError",
    "BudgetReservation",
    "CostSource",
    "ExtractedUsage",
    "GuardConfig",
    "GuardError",
    "LedgerEntry",
    "LoopDetectedError",
    "MCP_PROMPTS",
    "MCP_RESOURCES",
    "MCP_TOOLS",
    "MCPStdioProxy",
    "MODEL_PRICING_PER_1M",
    "MODEL_RATE_SPECS",
    "ModelRateSpec",
    "PRICING_CATALOG_SOURCES",
    "PRICING_CATALOG_VERSION",
    "PolicyRule",
    "PolicyViolationError",
    "SecurityScanResult",
    "SessionGuard",
    "SharedBudgetPool",
    "StepRecord",
    "ToolCatalogVerifier",
    "__version__",
    "audit_mcp_servers_config",
    "authorize_tool_call",
    "call_mcp_tool",
    "compute_transcript_spend_usd",
    "detect_secrets_and_pii",
    "discover_claude_session_files",
    "discover_mcp_config_paths",
    "estimate_cost_usd",
    "evaluate_claude_hook_event",
    "extract_usage_from_response",
    "generate_html_report",
    "get_pricing_catalog_metadata",
    "guarded_llm_call",
    "handle_mcp_server_message",
    "install_claude_hooks_config",
    "iter_jsonl_records",
    "load_jsonl_records",
    "normalize_untrusted_text",
    "redact_sensitive_data",
    "redact_trace_record",
    "register_model_pricing",
    "resolve_rate_spec",
    "run_claude_hook_cli",
    "run_mcp_server",
    "run_mcp_stdio_proxy",
    "scan_claude_sessions",
    "scan_session_jsonl",
    "scan_text_security",
    "wrap_mcp_servers_config",
]
