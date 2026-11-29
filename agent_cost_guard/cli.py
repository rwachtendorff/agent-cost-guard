"""CLI entrypoint for agent-cost-guard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config_wrap import wrap_mcp_servers_config
from .guard import GuardConfig, GuardError, SessionGuard
from .mcp_proxy import run_mcp_stdio_proxy
from .report_html import generate_html_report, load_jsonl_records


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


def _cmd_wrap_config(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config).expanduser()
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    blocked = [t.strip() for t in (args.blocked_tools or "").split(",") if t.strip()]
    servers = [s.strip() for s in (args.servers or "").split(",") if s.strip()] or None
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
        sys.stdout.write(rendered)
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

    p_wrap = sub.add_parser(
        "wrap-config",
        help="Wrap stdio mcpServers in Claude Desktop / Cursor / Windsurf JSON config with mcp-proxy",
    )
    p_wrap.add_argument("config", help="Path to claude_desktop_config.json or mcp.json")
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

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
