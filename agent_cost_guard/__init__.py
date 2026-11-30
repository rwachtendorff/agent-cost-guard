"""agent_cost_guard: Zero-dependency cost caps, loop detection, and tool guardrails for AI agents."""

from .adapters import ExtractedUsage, extract_usage_from_response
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
from .mcp_server import MCP_TOOLS, call_mcp_tool, handle_mcp_server_message, run_mcp_server
from .pricing import MODEL_PRICING_PER_1M, estimate_cost_usd, register_model_pricing
from .report_html import generate_html_report

__version__ = "0.2.0"

__all__ = [
    "BudgetExceededError",
    "ExtractedUsage",
    "GuardConfig",
    "GuardError",
    "LoopDetectedError",
    "MCP_TOOLS",
    "MCPStdioProxy",
    "MODEL_PRICING_PER_1M",
    "PolicyViolationError",
    "SessionGuard",
    "StepRecord",
    "__version__",
    "audit_mcp_servers_config",
    "call_mcp_tool",
    "discover_mcp_config_paths",
    "estimate_cost_usd",
    "extract_usage_from_response",
    "generate_html_report",
    "handle_mcp_server_message",
    "register_model_pricing",
    "run_mcp_server",
    "run_mcp_stdio_proxy",
    "wrap_mcp_servers_config",
]
