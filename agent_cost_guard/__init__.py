"""agent_cost_guard: Zero-dependency cost caps, loop detection, and tool guardrails for AI agents."""

from .adapters import ExtractedUsage, extract_usage_from_response
from .config_wrap import wrap_mcp_servers_config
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
from .pricing import MODEL_PRICING_PER_1M, estimate_cost_usd, register_model_pricing
from .report_html import generate_html_report

__version__ = "0.1.0"

__all__ = [
    "BudgetExceededError",
    "ExtractedUsage",
    "GuardConfig",
    "GuardError",
    "LoopDetectedError",
    "MCPStdioProxy",
    "MODEL_PRICING_PER_1M",
    "PolicyViolationError",
    "SessionGuard",
    "StepRecord",
    "__version__",
    "estimate_cost_usd",
    "extract_usage_from_response",
    "generate_html_report",
    "register_model_pricing",
    "run_mcp_stdio_proxy",
    "wrap_mcp_servers_config",
]
