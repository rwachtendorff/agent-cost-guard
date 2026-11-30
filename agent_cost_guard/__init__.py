"""agent_cost_guard: Zero-dependency cost caps, loop detection, and tool guardrails for AI agents."""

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
    GuardConfig,
    GuardError,
    LoopDetectedError,
    PolicyViolationError,
    SessionGuard,
    StepRecord,
)
from .mcp_proxy import MCPStdioProxy, run_mcp_stdio_proxy
from .mcp_server import (
    MCP_PROMPTS,
    MCP_RESOURCES,
    MCP_TOOLS,
    call_mcp_tool,
    handle_mcp_server_message,
    run_mcp_server,
)
from .pricing import MODEL_PRICING_PER_1M, estimate_cost_usd, register_model_pricing
from .report_html import generate_html_report
from .session_scan import (
    discover_claude_session_files,
    scan_claude_sessions,
    scan_session_jsonl,
)

__all__ = [
    "BudgetExceededError",
    "ExtractedUsage",
    "GuardConfig",
    "GuardError",
    "LoopDetectedError",
    "MCP_PROMPTS",
    "MCP_RESOURCES",
    "MCP_TOOLS",
    "MCPStdioProxy",
    "MODEL_PRICING_PER_1M",
    "PolicyViolationError",
    "SessionGuard",
    "StepRecord",
    "__version__",
    "audit_mcp_servers_config",
    "call_mcp_tool",
    "discover_claude_session_files",
    "discover_mcp_config_paths",
    "estimate_cost_usd",
    "evaluate_claude_hook_event",
    "extract_usage_from_response",
    "generate_html_report",
    "handle_mcp_server_message",
    "install_claude_hooks_config",
    "register_model_pricing",
    "run_claude_hook_cli",
    "run_mcp_server",
    "run_mcp_stdio_proxy",
    "scan_claude_sessions",
    "scan_session_jsonl",
    "wrap_mcp_servers_config",
]
