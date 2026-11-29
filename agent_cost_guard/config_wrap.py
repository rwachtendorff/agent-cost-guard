"""Idempotent helper to wrap Claude Desktop / Cursor / Windsurf MCP configs with agent-cost-guard."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _is_already_wrapped(command: str, args: List[Any]) -> bool:
    cmd_name = Path(command).name.lower()
    str_args = [str(a) for a in args]
    if "agent-cost-guard" in cmd_name and "mcp-proxy" in str_args:
        return True
    if "agent_cost_guard" in " ".join(str_args) and "mcp-proxy" in str_args:
        return True
    return False


def wrap_mcp_servers_config(
    config_data: Dict[str, Any],
    *,
    guard_command: str = "agent-cost-guard",
    repeat_limit: int = 3,
    max_steps: int = 40,
    oscillation_window: int = 6,
    blocked_tools: Iterable[str] = (),
    log_dir: Optional[str] = None,
    server_names: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """Wrap stdio entries under ``mcpServers`` with ``agent-cost-guard mcp-proxy``.

    Returns ``(updated_config, wrapped_server_names, skipped_server_names)``.
    Remote URL servers (no ``command``) and already-wrapped servers are preserved untouched.
    """
    updated = copy.deepcopy(config_data)
    servers = updated.get("mcpServers")
    if not isinstance(servers, dict):
        raise ValueError("Config JSON must contain an object at 'mcpServers'.")

    target_filter = set(server_names) if server_names is not None else None
    blocked_csv = ",".join(t.strip() for t in blocked_tools if t.strip())

    wrapped: List[str] = []
    skipped: List[str] = []

    for name, entry in servers.items():
        if target_filter is not None and name not in target_filter:
            skipped.append(name)
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("command"), str) or not entry.get("command"):
            skipped.append(name)
            continue

        orig_command = entry["command"]
        orig_args = entry.get("args") or []
        if not isinstance(orig_args, list):
            skipped.append(name)
            continue

        if _is_already_wrapped(orig_command, orig_args):
            skipped.append(name)
            continue

        new_args: List[str] = [
            "mcp-proxy",
            "--session-id",
            f"mcp-{name}",
            "--max-steps",
            str(max_steps),
            "--repeat-limit",
            str(repeat_limit),
            "--oscillation-window",
            str(oscillation_window),
        ]
        if blocked_csv:
            new_args.extend(["--blocked-tools", blocked_csv])
        if log_dir:
            safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
            new_args.extend(["--log", str(Path(log_dir) / f"{safe_name}.jsonl")])

        new_args.append("--")
        new_args.append(orig_command)
        new_args.extend(str(a) for a in orig_args)

        entry["command"] = guard_command
        entry["args"] = new_args
        wrapped.append(name)

    return updated, wrapped, skipped
