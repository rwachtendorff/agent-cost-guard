"""Zero-dependency native MCP (Model Context Protocol) STDIO server for AgentCostGuard.

Exposes 5 diagnostic & FinOps guardrail tools over JSON-RPC 2.0 stdio so any MCP
client (Claude Desktop, Claude Code, Cursor, Windsurf, Hermes) or registry crawler
can inspect and invoke AgentCostGuard directly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO

from ._version import __version__
from .config_wrap import audit_mcp_servers_config, wrap_mcp_servers_config
from .pricing import (
    MODEL_PRICING_PER_1M,
    PRICING_CATALOG_SOURCES,
    PRICING_CATALOG_VERSION,
    estimate_cost_usd,
    resolve_rate_spec,
)
from .report_html import iter_jsonl_records
from .security import redact_sensitive_data, scan_text_security
from .session_scan import scan_claude_sessions

SUPPORTED_PROTOCOL_VERSION = "2024-11-05"
SERVER_INSTRUCTIONS = (
    "Use AgentCostGuard tools to estimate LLM turn costs (including cache & reasoning tokens), "
    "scan untrusted tool outputs for prompt-injection, obfuscation, or secret exfiltration, "
    "audit mcpServers configurations for unprotected stdio servers, summarize AgentCostGuard "
    "JSONL traces, and retrospectively audit Claude Code JSONL session logs."
)

MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "estimate_llm_cost",
        "title": "Estimate LLM Turn Cost",
        "description": (
            "Estimate USD cost for an LLM turn using provider-aware pricing across "
            "Gemini, OpenAI, Anthropic, DeepSeek, and local models."
        ),
        "annotations": {
            "title": "Estimate LLM Turn Cost",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {
                    "type": "string",
                    "description": "Model identifier (e.g. gemini-2.5-flash, gpt-4o, claude-3.7-sonnet).",
                },
                "input_tokens": {"type": "integer", "minimum": 0},
                "output_tokens": {"type": "integer", "minimum": 0},
                "cached_input_tokens": {"type": "integer", "minimum": 0, "default": 0},
                "cache_write_tokens": {"type": "integer", "minimum": 0, "default": 0},
                "extra_reasoning_tokens": {"type": "integer", "minimum": 0, "default": 0},
            },
            "required": ["model", "input_tokens", "output_tokens"],
        },
    },
    {
        "name": "scan_prompt_injection",
        "title": "Scan Prompt Injection & Secret Exfiltration",
        "description": (
            "Scan untrusted text with Unicode/Base64/Hex normalization, deterministic secret/PII detection, "
            "and weighted prompt-injection heuristics."
        ),
        "annotations": {
            "title": "Scan Prompt Injection & Secret Exfiltration",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Untrusted text payload to inspect."},
                "source": {"type": "string", "default": "untrusted_text"},
                "score_threshold": {"type": "number", "minimum": 0.1, "maximum": 1.0, "default": 0.6},
                "block_on_secrets": {"type": "boolean", "default": False},
                "detect_pii": {"type": "boolean", "default": False},
            },
            "required": ["text"],
        },
    },
    {
        "name": "audit_mcp_config",
        "title": "Audit & Wrap MCP Server Config",
        "description": (
            "Audit an mcpServers JSON object for unprotected stdio MCP servers "
            "and optionally preview wrapped circuit-breaker config."
        ),
        "annotations": {
            "title": "Audit & Wrap MCP Server Config",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "config": {"type": "object", "description": "Parsed MCP config JSON object containing 'mcpServers'."},
                "repeat_limit": {"type": "integer", "minimum": 1, "default": 3},
                "max_steps": {"type": "integer", "minimum": 1, "default": 40},
                "include_wrapped_preview": {"type": "boolean", "default": True},
            },
            "required": ["config"],
        },
    },
    {
        "name": "summarize_jsonl_trace",
        "title": "Summarize AgentCostGuard JSONL Trace",
        "description": (
            "Stream-summarize total USD cost, tokens, steps, and blocked/warning events "
            "from an AgentCostGuard JSONL trace file."
        ),
        "annotations": {
            "title": "Summarize AgentCostGuard JSONL Trace",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "jsonl_path": {
                    "type": "string",
                    "description": "Path to JSONL trace generated by SessionGuard or mcp-proxy.",
                },
            },
            "required": ["jsonl_path"],
        },
    },
    {
        "name": "audit_claude_sessions",
        "title": "Audit Claude Code Session Logs",
        "description": (
            "Retrospectively scan Claude Code (~/.claude/projects) or custom JSONL session logs "
            "to quantify USD spend, detected tool loops, and potential savings."
        ),
        "annotations": {
            "title": "Audit Claude Code Session Logs",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of JSONL files or directories (defaults to ~/.claude/projects).",
                },
                "repeat_limit": {"type": "integer", "minimum": 2, "default": 3},
                "oscillation_window": {"type": "integer", "minimum": 4, "default": 6},
                "limit": {"type": "integer", "minimum": 1, "default": 25},
            },
        },
    },
]


MCP_RESOURCES: List[Dict[str, Any]] = [
    {
        "uri": "agent-cost-guard://pricing/models",
        "name": "Built-in LLM Token Pricing Catalog",
        "description": (
            "USD per 1M input/output tokens and cache multipliers for supported "
            "Gemini, OpenAI, Anthropic, DeepSeek, and local models."
        ),
        "mimeType": "application/json",
    },
    {
        "uri": "agent-cost-guard://docs/quick-reference",
        "name": "AgentCostGuard CLI & Guardrails Quick Reference",
        "description": (
            "Zero-dependency commands for MCP protection, Claude Code hooks (--max-usd), and session auditing."
        ),
        "mimeType": "text/markdown",
    },
]

MCP_PROMPTS: List[Dict[str, Any]] = [
    {
        "name": "audit-ai-spend",
        "description": (
            "Audit local Claude Code / agent JSONL sessions for runaway spend, loops, and potential USD savings."
        ),
        "arguments": [
            {
                "name": "repeat_limit",
                "description": "Consecutive identical tool calls before flagging a retry loop (default: 3).",
                "required": False,
            }
        ],
    },
    {
        "name": "harden-mcp-workspace",
        "description": (
            "Inspect an mcpServers config JSON and generate wrapped circuit-breaker commands "
            "for unprotected stdio servers."
        ),
        "arguments": [
            {
                "name": "max_steps",
                "description": "Maximum tool steps per MCP session (default: 40).",
                "required": False,
            }
        ],
    },
]


def read_mcp_resource(uri: str) -> Optional[Dict[str, Any]]:
    if uri == "agent-cost-guard://pricing/models":
        catalog = {}
        for model in sorted(MODEL_PRICING_PER_1M):
            spec = resolve_rate_spec(model)
            catalog[model] = {
                "input_usd_per_1m": spec.input_usd_per_1m,
                "output_usd_per_1m": spec.output_usd_per_1m,
                "cached_read_discount": spec.cached_read_discount,
                "cache_write_multiplier": spec.cache_write_multiplier,
                "effective_date": spec.effective_date,
                "source_url": spec.source_url,
                "provider": spec.provider,
            }
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(
                        {
                            "version": __version__,
                            "catalog_version": PRICING_CATALOG_VERSION,
                            "sources": PRICING_CATALOG_SOURCES,
                            "models": catalog,
                        },
                        indent=2,
                    ),
                }
            ]
        }
    if uri == "agent-cost-guard://docs/quick-reference":
        md = (
            f"# AgentCostGuard v{__version__} Quick Reference\n\n"
            "- `agent-cost-guard doctor`: Check local MCP configs, Claude Code hooks, and past session loop savings.\n"
            "- `agent-cost-guard scan-sessions --html claude_audit.html`: Audit ~/.claude/projects JSONL logs.\n"
            "- `agent-cost-guard install-hooks .claude/settings.json --max-usd 2.50 --write --backup`: "
            "Lock-safe USD + loop hooks.\n"
            "- `agent-cost-guard wrap-config --discover --repeat-limit 3 --write --backup`: "
            "Wrap unprotected stdio MCP servers.\n"
            "- `agent-cost-guard mcp-server`: Run this native MCP server (5 tools, 2 resources, 2 prompts).\n"
        )
        return {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": md}]}
    return None


def get_mcp_prompt(name: str, arguments: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if name == "audit-ai-spend":
        repeat_limit = arguments.get("repeat_limit", "3")
        return {
            "description": "Audit local Claude Code / agent JSONL sessions for runaway spend and tool loops.",
            "messages": [
                {
                    "role": "user",
                    "content": {
                        "type": "text",
                        "text": (
                            f"Run the `audit_claude_sessions` tool with repeat_limit={repeat_limit} and summarize: "
                            "(1) total USD spend by model, (2) any identical or ping-pong tool loops detected, and "
                            "(3) estimated potential USD savings if AgentCostGuard circuit breakers were active."
                        ),
                    },
                }
            ],
        }
    if name == "harden-mcp-workspace":
        max_steps = arguments.get("max_steps", "40")
        return {
            "description": "Inspect an mcpServers config JSON and wrap unprotected stdio servers.",
            "messages": [
                {
                    "role": "user",
                    "content": {
                        "type": "text",
                        "text": (
                            f"Inspect my mcpServers JSON using `audit_mcp_config` with max_steps={max_steps} "
                            "and include_wrapped_preview=true. Highlight every unprotected_stdio server and show "
                            "the minimal wrapped diff."
                        ),
                    },
                }
            ],
        }
    return None


def _tool_result(payload: Any, is_error: bool = False) -> Dict[str, Any]:
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    res: Dict[str, Any] = {"content": [{"type": "text", "text": text}]}
    if isinstance(payload, dict):
        res["structuredContent"] = payload
    if is_error:
        res["isError"] = True
    return res


def call_mcp_tool(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    if name == "estimate_llm_cost":
        model = str(arguments.get("model") or "")
        tin = int(arguments.get("input_tokens") or 0)
        tout = int(arguments.get("output_tokens") or 0)
        tcached = int(arguments.get("cached_input_tokens") or 0)
        twrite = int(arguments.get("cache_write_tokens") or 0)
        treason = int(arguments.get("extra_reasoning_tokens") or 0)
        spec = resolve_rate_spec(model)
        cost = estimate_cost_usd(
            model,
            input_tokens=tin,
            output_tokens=tout,
            cached_input_tokens=tcached,
            cache_write_tokens=twrite,
            extra_reasoning_tokens=treason,
        )
        return _tool_result(
            {
                "model": model,
                "provider": spec.provider,
                "known_pricing": model.lower() in MODEL_PRICING_PER_1M,
                "cached_read_discount": spec.cached_read_discount,
                "cache_write_multiplier": spec.cache_write_multiplier,
                "input_tokens": tin,
                "output_tokens": tout,
                "cached_input_tokens": tcached,
                "cache_write_tokens": twrite,
                "extra_reasoning_tokens": treason,
                "estimated_cost_usd": round(cost, 8),
            }
        )

    if name == "scan_prompt_injection":
        text = str(arguments.get("text") or "")
        source = str(arguments.get("source") or "untrusted_text")
        threshold = float(arguments.get("score_threshold") or 0.60)
        block_secrets = bool(arguments.get("block_on_secrets", False))
        detect_pii = bool(arguments.get("detect_pii", False))

        scan = scan_text_security(
            text,
            score_threshold=threshold,
            block_on_secrets=block_secrets,
            detect_pii=detect_pii,
        )
        payload: Dict[str, Any] = {
            "safe": scan.safe,
            "source": source,
            "risk_score": scan.risk_score,
            "control_type": scan.control_type,
            "matched_rules": list(scan.matched_rules),
            "evasion_signals": list(scan.evasion_signals),
            "detected_secrets": list(scan.detected_secrets),
            "reason": scan.reason or None,
        }
        if scan.detected_secrets:
            redacted, _ = redact_sensitive_data(text, redact_pii=detect_pii)
            payload["redacted_preview"] = redacted[:500]
        return _tool_result(payload)

    if name == "audit_mcp_config":
        cfg = arguments.get("config")
        if not isinstance(cfg, dict):
            return _tool_result({"error": "'config' must be an object containing 'mcpServers'"}, is_error=True)
        audit = audit_mcp_servers_config(cfg)
        payload = {"audit": audit}
        if arguments.get("include_wrapped_preview", True):
            wrapped_cfg, wrapped, skipped = wrap_mcp_servers_config(
                cfg,
                repeat_limit=int(arguments.get("repeat_limit") or 3),
                max_steps=int(arguments.get("max_steps") or 40),
            )
            payload["wrapped_preview"] = wrapped_cfg
            payload["would_wrap"] = wrapped
            payload["would_skip"] = skipped
        return _tool_result(payload)

    if name == "summarize_jsonl_trace":
        path_str = str(arguments.get("jsonl_path") or "")
        p = Path(path_str).expanduser()
        if not p.exists():
            return _tool_result({"error": f"Trace file not found: {p}"}, is_error=True)
        total_records = 0
        total_cost = 0.0
        total_in = 0
        total_out = 0
        blocked_events: List[Dict[str, Any]] = []
        for r in iter_jsonl_records(p):
            total_records += 1
            total_cost += float(r.get("cost_usd") or 0.0)
            total_in += int(r.get("input_tokens") or 0)
            total_out += int(r.get("output_tokens") or 0)
            if str(r.get("status") or "ok") != "ok" and len(blocked_events) < 100:
                blocked_events.append(
                    {
                        "step_index": r.get("step_index"),
                        "tool_name": r.get("tool_name"),
                        "status": r.get("status"),
                        "note": r.get("note"),
                    }
                )
        return _tool_result(
            {
                "jsonl_path": str(p),
                "total_records": total_records,
                "total_input_tokens": total_in,
                "total_output_tokens": total_out,
                "total_cost_usd": round(total_cost, 6),
                "blocked_count": len(blocked_events),
                "blocked_events": blocked_events,
            }
        )

    if name == "audit_claude_sessions":
        raw_paths = arguments.get("paths")
        if raw_paths is not None and not isinstance(raw_paths, list):
            return _tool_result({"error": "'paths' must be an array of strings"}, is_error=True)
        res = scan_claude_sessions(
            paths=[str(p) for p in raw_paths] if raw_paths else None,
            repeat_limit=int(arguments.get("repeat_limit") or 3),
            oscillation_window=int(arguments.get("oscillation_window") or 6),
            limit=int(arguments.get("limit") or 25),
        )
        return _tool_result(res)

    return _tool_result({"error": f"Unknown tool: {name}"}, is_error=True)


def handle_mcp_server_message(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Process one JSON-RPC 2.0 request/notification for the native MCP server."""
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized" or req_id is None:
        return None

    if method == "initialize":
        client_proto = params.get("protocolVersion") if isinstance(params, dict) else None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": client_proto or SUPPORTED_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"listChanged": False},
                    "prompts": {"listChanged": False},
                },
                "serverInfo": {"name": "agent-cost-guard", "version": __version__},
                "instructions": SERVER_INSTRUCTIONS,
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": MCP_RESOURCES}}

    if method == "resources/read":
        uri = str(params.get("uri") or "") if isinstance(params, dict) else ""
        res_payload = read_mcp_resource(uri)
        if res_payload is None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Resource not found: {uri}"},
            }
        return {"jsonrpc": "2.0", "id": req_id, "result": res_payload}

    if method == "prompts/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": MCP_PROMPTS}}

    if method == "prompts/get":
        prompt_name = str(params.get("name") or "") if isinstance(params, dict) else ""
        prompt_args = params.get("arguments") or {} if isinstance(params, dict) else {}
        if not isinstance(prompt_args, dict):
            prompt_args = {}
        prompt_payload = get_mcp_prompt(prompt_name, prompt_args)
        if prompt_payload is None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Prompt not found: {prompt_name}"},
            }
        return {"jsonrpc": "2.0", "id": req_id, "result": prompt_payload}

    if method == "tools/call":
        if not isinstance(params, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params for tools/call"},
            }
        tool_name = str(params.get("name") or "")
        tool_args = params.get("arguments") or {}
        if not isinstance(tool_args, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Tool arguments must be a JSON object"},
            }
        try:
            result = call_mcp_tool(tool_name, tool_args)
        except Exception as exc:
            result = _tool_result({"error": str(exc)}, is_error=True)
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_mcp_server(
    client_in: Optional[TextIO] = None,
    client_out: Optional[TextIO] = None,
) -> int:
    """Run the native AgentCostGuard MCP STDIO server loop."""
    c_in = client_in or sys.stdin
    c_out = client_out or sys.stdout
    for raw_line in c_in:
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            msg = json.loads(stripped)
        except json.JSONDecodeError:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            c_out.write(json.dumps(resp, ensure_ascii=False) + "\n")
            c_out.flush()
            continue
        if not isinstance(msg, dict):
            continue
        reply = handle_mcp_server_message(msg)
        if reply is not None:
            c_out.write(json.dumps(reply, ensure_ascii=False) + "\n")
            c_out.flush()
    return 0
