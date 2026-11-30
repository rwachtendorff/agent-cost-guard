"""CLI entrypoint for agent-cost-guard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .claude_hooks import install_claude_hooks_config, run_claude_hook_cli
from .config_wrap import (
    audit_mcp_servers_config,
    discover_mcp_config_paths,
    wrap_mcp_servers_config,
)
from .guard import GuardConfig, GuardError, SessionGuard
from .mcp_proxy import run_mcp_stdio_proxy
from .mcp_server import run_mcp_server
from .report_html import generate_html_report, load_jsonl_records
from .session_scan import scan_claude_sessions


def _cmd_demo(args: argparse.Namespace) -> int:
    log_path = Path(args.log)
    if log_path.exists():
        log_path.unlink()
    guard = SessionGuard(
        session_id="demo-agent-run",
        config=GuardConfig(
            max_cost_usd=0.05,
            max_steps=15,
            repeat_tool_threshold=3,
            jsonl_log_path=str(log_path),
        ),
    )
    turns = [
        ("gemini-2.5-flash", 1200, 350, "search_docs", {"q": "gcp cloud run pricing"}),
        ("gemini-2.5-flash", 1800, 420, "fetch_url", {"url": "https://example.com/pricing"}),
        ("gemini-2.5-flash", 2100, 180, "fetch_url", {"url": "https://example.com/pricing"}),
        ("gemini-2.5-flash", 2300, 190, "fetch_url", {"url": "https://example.com/pricing"}),
    ]
    blocked_reason = None
    for model, tin, tout, tool, targs in turns:
        try:
            guard.record_turn(model, tin, tout, tool_name=tool, tool_args=targs)
        except GuardError as exc:
            blocked_reason = str(exc)
            break

    report_path = generate_html_report(log_path, args.html)
    print(
        json.dumps(
            {
                "summary": guard.summary(),
                "blocked_reason": blocked_reason,
                "log_path": str(log_path),
                "html_report": str(report_path),
            },
            indent=2,
        )
    )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    out = generate_html_report(args.jsonl, args.out)
    records = load_jsonl_records(args.jsonl)
    print(f"Generated {out} ({len(records)} records).")
    return 0


def _cmd_mcp_proxy(args: argparse.Namespace) -> int:
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Error: provide target MCP server command after '--'", file=sys.stderr)
        return 2
    blocked = tuple(t.strip() for t in (args.blocked_tools or "").split(",") if t.strip())
    guard = SessionGuard(
        session_id=args.session_id,
        config=GuardConfig(
            max_steps=args.max_steps,
            repeat_tool_threshold=args.repeat_limit,
            oscillation_window=args.oscillation_window,
            blocked_tools=blocked,
            jsonl_log_path=args.log,
        ),
    )
    return run_mcp_stdio_proxy(cmd, guard=guard)


def _cmd_mcp_server(_args: argparse.Namespace) -> int:
    return run_mcp_server()


def _cmd_audit(args: argparse.Namespace) -> int:
    targets = [Path(p).expanduser() for p in args.configs] if args.configs else discover_mcp_config_paths()
    if not targets:
        payload = {"configs": [], "unprotected_count": 0}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print("No MCP client config files discovered.")
        return 0

    reports = []
    unprotected_total = 0
    for path in targets:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            summary = audit_mcp_servers_config(data)
            unprotected_total += len(summary["unprotected_stdio"])
            reports.append({"path": str(path), **summary})
        except Exception as exc:
            reports.append({"path": str(path), "error": str(exc)})

    if args.json:
        print(json.dumps({"configs": reports, "unprotected_count": unprotected_total}, indent=2))
    else:
        for rep in reports:
            if "error" in rep:
                print(f"{rep['path']}: skipped ({rep['error']})")
            else:
                print(
                    f"{rep['path']}: total={rep['total']} protected={len(rep['protected'])} "
                    f"unprotected_stdio={rep['unprotected_stdio']} remote={len(rep['remote'])}"
                )
    return 0


def _cmd_wrap_config(args: argparse.Namespace) -> int:
    if args.discover:
        targets = discover_mcp_config_paths()
    elif args.config:
        targets = [Path(args.config).expanduser()]
    else:
        print("Error: provide a config path or pass --discover", file=sys.stderr)
        return 2

    if not targets:
        print("No MCP config files found to wrap.")
        return 0

    blocked = [t.strip() for t in (args.blocked_tools or "").split(",") if t.strip()]
    servers = [s.strip() for s in (args.servers or "").split(",") if s.strip()] or None
    for cfg_path in targets:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        updated, wrapped, skipped = wrap_mcp_servers_config(
            data,
            guard_command=args.guard_command,
            repeat_limit=args.repeat_limit,
            max_steps=args.max_steps,
            oscillation_window=args.oscillation_window,
            blocked_tools=blocked,
            log_dir=args.log_dir,
            server_names=servers,
        )
        rendered = json.dumps(updated, indent=2, ensure_ascii=False) + "\n"
        if args.write:
            if args.backup:
                bak_path = cfg_path.with_suffix(cfg_path.suffix + ".bak")
                bak_path.write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
            cfg_path.write_text(rendered, encoding="utf-8")
            print(f"Updated {cfg_path} (wrapped={wrapped}, skipped={skipped}).")
        else:
            if len(targets) > 1:
                print(f"# --- {cfg_path} ---")
            sys.stdout.write(rendered)
    return 0


def _cmd_claude_hook(args: argparse.Namespace) -> int:
    blocked = tuple(t.strip() for t in (args.blocked_tools or "").split(",") if t.strip())
    cfg = GuardConfig(
        max_steps=args.max_steps,
        repeat_tool_threshold=args.repeat_limit,
        oscillation_window=args.oscillation_window,
        blocked_tools=blocked,
        jsonl_log_path=args.log,
    )
    state_dir = Path(args.state_dir).expanduser() if args.state_dir else None
    return run_claude_hook_cli(config=cfg, state_dir=state_dir, max_usd=args.max_usd)


def _cmd_install_hooks(args: argparse.Namespace) -> int:
    target = Path(args.settings).expanduser()
    if target.exists():
        data = json.loads(target.read_text(encoding="utf-8"))
    else:
        data = {}
    blocked = [t.strip() for t in (args.blocked_tools or "").split(",") if t.strip()]
    updated, changed = install_claude_hooks_config(
        data,
        guard_command=args.guard_command,
        max_steps=args.max_steps,
        repeat_limit=args.repeat_limit,
        oscillation_window=args.oscillation_window,
        max_usd=args.max_usd,
        blocked_tools=blocked,
        log_path=args.log,
    )
    rendered = json.dumps(updated, indent=2, ensure_ascii=False) + "\n"
    if args.write:
        target.parent.mkdir(parents=True, exist_ok=True)
        if args.backup and target.exists():
            bak_path = target.with_suffix(target.suffix + ".bak")
            bak_path.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
        target.write_text(rendered, encoding="utf-8")
        print(f"Updated {target} (changed={changed}).")
    else:
        sys.stdout.write(rendered)
    return 0


def _cmd_scan_sessions(args: argparse.Namespace) -> int:
    report = scan_claude_sessions(
        paths=args.paths or None,
        repeat_limit=args.repeat_limit,
        oscillation_window=args.oscillation_window,
        limit=args.limit,
        html_out=args.html,
    )
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(
            f"Scanned {report['sessions_scanned']} session(s): "
            f"total_cost=${report['total_cost_usd']:.4f} | "
            f"loops_detected={report['total_loop_events']} | "
            f"potential_savings=${report['potential_savings_usd']:.4f}"
        )
        for sess in report["sessions"][:10]:
            print(
                f"  - {sess['session_id']}: steps={sess['steps']} "
                f"cost=${sess['total_cost_usd']:.4f} "
                f"loops={sess['loop_events_count']} "
                f"savings=${sess['potential_savings_usd']:.4f}"
            )
        if report.get("html_report"):
            print(f"HTML audit report written to: {report['html_report']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-cost-guard")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run a simulated loop-blocking demo and build HTML report")
    p_demo.add_argument("--log", default="demo_trace.jsonl")
    p_demo.add_argument("--html", default="demo_report.html")
    p_demo.set_defaults(func=_cmd_demo)

    p_rep = sub.add_parser("report", help="Generate standalone HTML audit report from JSONL trace")
    p_rep.add_argument("jsonl", help="Path to JSONL trace file")
    p_rep.add_argument("--out", default="agent_audit_report.html", help="Output HTML path")
    p_rep.set_defaults(func=_cmd_report)

    p_mcp = sub.add_parser("mcp-proxy", help="Wrap any stdio MCP server with loop & policy circuit breakers")
    p_mcp.add_argument("--session-id", default="mcp-stdio-session")
    p_mcp.add_argument("--max-steps", type=int, default=40)
    p_mcp.add_argument("--repeat-limit", type=int, default=3)
    p_mcp.add_argument("--oscillation-window", type=int, default=6)
    p_mcp.add_argument("--blocked-tools", default="", help="Comma-separated tool names to block")
    p_mcp.add_argument("--log", default=None, help="Optional JSONL audit log path")
    p_mcp.add_argument("command", nargs=argparse.REMAINDER, help="Target MCP server command after '--'")
    p_mcp.set_defaults(func=_cmd_mcp_proxy)

    p_srv = sub.add_parser(
        "mcp-server",
        help="Run native MCP stdio server exposing cost estimation, prompt scan, config audit, and trace tools",
    )
    p_srv.set_defaults(func=_cmd_mcp_server)

    p_aud = sub.add_parser(
        "audit",
        help="Discover or inspect MCP client configs for unprotected stdio servers",
    )
    p_aud.add_argument("configs", nargs="*", help="Optional config paths (defaults to auto-discovery)")
    p_aud.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_aud.set_defaults(func=_cmd_audit)

    p_wrap = sub.add_parser(
        "wrap-config",
        help="Wrap stdio mcpServers in Claude Desktop / Cursor / Windsurf JSON config with mcp-proxy",
    )
    p_wrap.add_argument("config", nargs="?", help="Path to claude_desktop_config.json or mcp.json")
    p_wrap.add_argument("--discover", action="store_true", help="Auto-discover Claude/Cursor/Windsurf/VS Code MCP configs")
    p_wrap.add_argument("--guard-command", default="agent-cost-guard")
    p_wrap.add_argument("--max-steps", type=int, default=40)
    p_wrap.add_argument("--repeat-limit", type=int, default=3)
    p_wrap.add_argument("--oscillation-window", type=int, default=6)
    p_wrap.add_argument("--blocked-tools", default="", help="Comma-separated tool names to block")
    p_wrap.add_argument("--log-dir", default=None, help="Directory for per-server JSONL audit logs")
    p_wrap.add_argument("--servers", default="", help="Optional comma-separated server keys to wrap")
    p_wrap.add_argument("--write", action="store_true", help="Write changes back to config file (default: stdout dry-run)")
    p_wrap.add_argument("--backup", action="store_true", help="Create .bak copy when --write is set")
    p_wrap.set_defaults(func=_cmd_wrap_config)

    p_chook = sub.add_parser(
        "claude-hook",
        help="Evaluate a Claude Code PreToolUse/PostToolUse JSON hook payload from stdin",
    )
    p_chook.add_argument("--max-steps", type=int, default=80)
    p_chook.add_argument("--repeat-limit", type=int, default=3)
    p_chook.add_argument("--oscillation-window", type=int, default=6)
    p_chook.add_argument("--max-usd", type=float, default=0.0, help="Optional live USD cap evaluated against transcript_path")
    p_chook.add_argument("--blocked-tools", default="", help="Comma-separated tool names to block")
    p_chook.add_argument("--state-dir", default=None, help="Directory for per-session hook state files")
    p_chook.add_argument("--log", default=None, help="Optional JSONL audit log path")
    p_chook.set_defaults(func=_cmd_claude_hook)

    p_ihook = sub.add_parser(
        "install-hooks",
        help="Install AgentCostGuard PreToolUse/PostToolUse hooks into .claude/settings.json",
    )
    p_ihook.add_argument("settings", nargs="?", default=".claude/settings.json", help="Path to Claude settings.json")
    p_ihook.add_argument("--guard-command", default="agent-cost-guard")
    p_ihook.add_argument("--max-steps", type=int, default=80)
    p_ihook.add_argument("--repeat-limit", type=int, default=3)
    p_ihook.add_argument("--oscillation-window", type=int, default=6)
    p_ihook.add_argument("--max-usd", type=float, default=0.0, help="Optional live USD cap for claude-hook")
    p_ihook.add_argument("--blocked-tools", default="", help="Comma-separated tool names to block")
    p_ihook.add_argument("--log", default=None, help="Optional JSONL audit log path")
    p_ihook.add_argument("--write", action="store_true", help="Write changes back to settings.json (default: stdout dry-run)")
    p_ihook.add_argument("--backup", action="store_true", help="Create .bak copy when --write is set")
    p_ihook.set_defaults(func=_cmd_install_hooks)

    p_scan = sub.add_parser(
        "scan-sessions",
        help="Retrospectively scan Claude Code (~/.claude/projects) or JSONL session logs for spend and loops",
    )
    p_scan.add_argument("paths", nargs="*", help="Optional JSONL files or directories (defaults to ~/.claude/projects)")
    p_scan.add_argument("--repeat-limit", type=int, default=3)
    p_scan.add_argument("--oscillation-window", type=int, default=6)
    p_scan.add_argument("--limit", type=int, default=25)
    p_scan.add_argument("--html", default=None, help="Optional output HTML audit report path")
    p_scan.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_scan.set_defaults(func=_cmd_scan_sessions)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
