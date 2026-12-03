"""Idempotent helper to wrap Claude Desktop / Cursor / Windsurf / VS Code MCP configs with agent-cost-guard."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def discover_mcp_config_paths(
    home_dir: Optional[Path] = None,
    cwd: Optional[Path] = None,
) -> List[Path]:
    """Return existing MCP client config JSON files across Claude, Cursor, Windsurf, Cline, and VS Code."""
    home = (home_dir or Path.home()).expanduser()
    work = (cwd or Path.cwd()).expanduser()
    candidates: List[Path] = [
        home / ".cursor" / "mcp.json",
        home / ".codeium" / "windsurf" / "mcp_config.json",
        home / ".claude.json",
        home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json",
        home / ".config" / "Claude" / "claude_desktop_config.json",
        home / ".config" / "Code" / "User" / "mcp.json",
        home / ".config" / "cline" / "cline_mcp_settings.json",
        work / ".mcp.json",
        work / ".vscode" / "mcp.json",
    ]
    appdata = os.environ.get("APPDATA")
    if appdata and home_dir is None:
        candidates.append(Path(appdata) / "Claude" / "claude_desktop_config.json")
        candidates.append(Path(appdata) / "Code" / "User" / "mcp.json")

    found: List[Path] = []
    seen = set()
    for p in candidates:
        resolved = p.resolve() if p.exists() else p
        if p.exists() and p.is_file() and str(resolved) not in seen:
            seen.add(str(resolved))
            found.append(p)
    return found


def audit_mcp_servers_config(config_data: Dict[str, Any]) -> Dict[str, Any]:
    """Classify servers under ``mcpServers`` into protected, unprotected_stdio, remote, and invalid."""
    servers = config_data.get("mcpServers")
    if not isinstance(servers, dict):
        raise ValueError("Config JSON must contain an object at 'mcpServers'.")

    protected: List[str] = []
    unprotected_stdio: List[str] = []
    remote: List[str] = []
    invalid: List[str] = []

    for name, entry in servers.items():
        if not isinstance(entry, dict):
            invalid.append(name)
            continue
        cmd = entry.get("command")
        if isinstance(cmd, str) and cmd:
            args = entry.get("args") or []
            if isinstance(args, list) and _is_already_wrapped(cmd, args):
                protected.append(name)
            else:
                unprotected_stdio.append(name)
        elif isinstance(entry.get("url"), str) and entry.get("url"):
            remote.append(name)
        else:
            invalid.append(name)

    return {
        "total": len(servers),
        "protected": protected,
        "unprotected_stdio": unprotected_stdio,
        "remote": remote,
        "invalid": invalid,
    }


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
    mode: str = "block",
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
        if mode != "block":
            new_args.extend(["--mode", mode])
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
