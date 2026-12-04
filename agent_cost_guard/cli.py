"""CLI entrypoint for agent-cost-guard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ._version import __version__
from .claude_hooks import install_claude_hooks_config, run_claude_hook_cli
from .config_wrap import (
    audit_mcp_servers_config,
    discover_mcp_config_paths,
    wrap_mcp_servers_config,
)
from .guard import GuardConfig, GuardError, SessionGuard
from .mcp_proxy import run_mcp_stdio_proxy
from .mcp_server import run_mcp_server
from .pricing import (
    MODEL_PRICING_PER_1M,
    estimate_cost_usd,
    get_pricing_catalog_metadata,
    resolve_rate_spec,
)
from .report_html import generate_html_report, iter_jsonl_records
from .security import scan_text_security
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
    count = sum(1 for _ in iter_jsonl_records(args.jsonl))
    print(f"Generated {out} ({count} records).")
    return 0


def _cmd_mcp_proxy(args: argparse.Namespace) -> int:
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Error: provide target MCP server command after '--'", file=sys.stderr)
        return 2
    blocked = tuple(t.strip() for t in (args.blocked_tools or "").split(",") if t.strip())
    allowed = tuple(t.strip() for t in (args.allowed_tools or "").split(",") if t.strip())
    cfg = GuardConfig(
        max_steps=args.max_steps,
        max_total_tokens=args.max_tokens,
        max_cost_usd=args.max_cost_usd,
        max_concurrent_requests=args.max_concurrent,
        repeat_tool_threshold=args.repeat_limit,
        oscillation_window=args.oscillation_window,
        blocked_tools=blocked,
        allowed_tools=allowed,
        enforcement_mode=args.mode,
        unknown_model_policy=args.unknown_model_policy,
        redact_logs=args.redact_logs,
        jsonl_log_path=args.log,
        state_path=args.state_path,
    )
    guard = SessionGuard.load_or_create(session_id=args.session_id, config=cfg)
    return run_mcp_stdio_proxy(cmd, guard=guard, model=args.model)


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
            mode=args.mode,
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
        enforcement_mode=args.mode,
        redact_logs=args.redact_logs,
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
        mode=args.mode,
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


def _has_agent_cost_guard_hook(hooks_obj: object, event_name: str) -> bool:
    if not isinstance(hooks_obj, dict):
        return False
    entries = hooks_obj.get(event_name)
    if not isinstance(entries, list):
        return False
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        for hk in entry.get("hooks", []):
            if isinstance(hk, dict) and "claude-hook" in str(hk.get("command") or ""):
                return True
    return False


def _cmd_doctor(args: argparse.Namespace) -> int:
    mcp_paths = [Path(p).expanduser() for p in args.configs] if args.configs else discover_mcp_config_paths()
    mcp_reports = []
    unprotected_total = 0
    for cfg_path in mcp_paths:
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            summary = audit_mcp_servers_config(data)
            unprotected_total += len(summary["unprotected_stdio"])
            mcp_reports.append({"path": str(cfg_path), **summary})
        except Exception as exc:
            mcp_reports.append({"path": str(cfg_path), "error": str(exc)})

    settings_candidates = (
        [Path(args.settings).expanduser()]
        if args.settings
        else [Path(".claude/settings.json"), Path.home() / ".claude" / "settings.json"]
    )
    hooks_status = []
    hooks_protected = False
    for sp in settings_candidates:
        if not sp.exists():
            continue
        try:
            sdata = json.loads(sp.read_text(encoding="utf-8"))
            hooks_obj = sdata.get("hooks", {})
            pre_ok = _has_agent_cost_guard_hook(hooks_obj, "PreToolUse")
            post_ok = _has_agent_cost_guard_hook(hooks_obj, "PostToolUse")
            if pre_ok and post_ok:
                hooks_protected = True
            hooks_status.append({"path": str(sp), "pre_tool_use": pre_ok, "post_tool_use": post_ok})
        except Exception as exc:
            hooks_status.append({"path": str(sp), "error": str(exc)})

    session_summary = None
    if not args.skip_sessions:
        session_paths = args.session_paths or None
        session_summary = scan_claude_sessions(paths=session_paths, limit=25)

    recommendations = []
    if unprotected_total > 0:
        recommendations.append(
            "agent-cost-guard wrap-config --discover --repeat-limit 3 --log-dir ./mcp_traces --write --backup"
        )
    if not hooks_protected:
        recommendations.append(
            "agent-cost-guard install-hooks .claude/settings.json --max-usd 2.50 --write --backup"
        )
    if session_summary and session_summary.get("total_loop_events", 0) > 0:
        recommendations.append("agent-cost-guard scan-sessions --html claude_audit.html")

    verdict = "READY" if (unprotected_total == 0 and hooks_protected) else "ACTION_NEEDED"
    payload = {
        "version": __version__,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "models_supported": len(MODEL_PRICING_PER_1M),
        "verdict": verdict,
        "mcp_configs_checked": len(mcp_reports),
        "unprotected_mcp_stdio_count": unprotected_total,
        "mcp_configs": mcp_reports,
        "claude_hooks_protected": hooks_protected,
        "claude_settings_checked": hooks_status,
        "session_audit": (
            {
                "sessions_scanned": session_summary["sessions_scanned"],
                "total_cost_usd": session_summary["total_cost_usd"],
                "total_loop_events": session_summary["total_loop_events"],
                "potential_savings_usd": session_summary["potential_savings_usd"],
            }
            if session_summary is not None
            else None
        ),
        "recommendations": recommendations,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(
            f"AgentCostGuard Doctor v{__version__} "
            f"(Python {payload['python']}, {payload['models_supported']} models)"
        )
        print(f"Status: {verdict}")
        print(f"  MCP configs checked: {len(mcp_reports)} | unprotected stdio servers: {unprotected_total}")
        print(f"  Claude Code Pre/PostToolUse hooks active: {hooks_protected}")
        if session_summary is not None:
            print(
                f"  Past sessions scanned: {session_summary['sessions_scanned']} | "
                f"spend=${session_summary['total_cost_usd']:.4f} | "
                f"loops={session_summary['total_loop_events']} | "
                f"potential_savings=${session_summary['potential_savings_usd']:.4f}"
            )
        if recommendations:
            print("Recommended next commands:")
            for rec in recommendations:
                print(f"  $ {rec}")
    return 0


def _cmd_estimate(args: argparse.Namespace) -> int:
    if args.list_models:
        rows = [
            {
                "model": model,
                "provider": resolve_rate_spec(model).provider,
                "input_usd_per_1m": rates[0],
                "output_usd_per_1m": rates[1],
                "cached_read_discount": resolve_rate_spec(model).cached_read_discount,
                "effective_date": resolve_rate_spec(model).effective_date,
                "source_url": resolve_rate_spec(model).source_url,
            }
            for model, rates in MODEL_PRICING_PER_1M.items()
        ]
        if args.json:
            meta = get_pricing_catalog_metadata()
            print(json.dumps({**meta, "models": rows, "count": len(rows)}, indent=2))
        else:
            print(f"Supported models ({len(rows)}):")
            for r in rows:
                print(
                    f"  {r['model']:22s} in=${r['input_usd_per_1m']:.3f}/1M  "
                    f"out=${r['output_usd_per_1m']:.3f}/1M  cache={r['cached_read_discount']:.2f}x"
                )
        return 0

    if not args.model:
        print("Error: provide a model name or pass --list-models", file=sys.stderr)
        return 2

    spec = resolve_rate_spec(args.model, unknown_policy=args.unknown_model_policy)
    cost = estimate_cost_usd(
        args.model,
        input_tokens=args.input_tokens,
        output_tokens=args.output_tokens,
        cached_input_tokens=args.cached_tokens,
        cache_write_tokens=args.cache_write_tokens,
        extra_reasoning_tokens=args.reasoning_tokens,
        modality=args.modality,
        unknown_policy=args.unknown_model_policy,
    )
    payload = {
        "model": args.model,
        "provider": spec.provider,
        "modality": args.modality,
        "effective_date": spec.effective_date,
        "source_url": spec.source_url,
        "input_tokens": args.input_tokens,
        "output_tokens": args.output_tokens,
        "cached_tokens": args.cached_tokens,
        "cache_write_tokens": args.cache_write_tokens,
        "reasoning_tokens": args.reasoning_tokens,
        "input_usd_per_1m": spec.input_usd_per_1m,
        "output_usd_per_1m": spec.output_usd_per_1m,
        "cached_read_discount": spec.cached_read_discount,
        "estimated_cost_usd": cost,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"{args.model}: ${cost:.6f} USD "
            f"(in={args.input_tokens:,}, out={args.output_tokens:,}, cached={args.cached_tokens:,})"
        )
    return 0


def _cmd_scan_text(args: argparse.Namespace) -> int:
    text = sys.stdin.read() if args.text == "-" else args.text
    res = scan_text_security(
        text,
        score_threshold=args.threshold,
        block_on_secrets=args.block_secrets,
        detect_pii=args.detect_pii,
    )
    payload = {
        "safe": res.safe,
        "risk_score": res.risk_score,
        "control_type": res.control_type,
        "matched_rules": list(res.matched_rules),
        "evasion_signals": list(res.evasion_signals),
        "detected_secrets": list(res.detected_secrets),
        "reason": res.reason or None,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if res.safe else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-cost-guard")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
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
    p_mcp.add_argument("--model", default="mcp-stdio", help="Model identifier for optional traffic estimation")
    p_mcp.add_argument("--max-steps", type=int, default=40)
    p_mcp.add_argument("--max-tokens", type=int, default=250_000)
    p_mcp.add_argument("--max-cost-usd", type=float, default=1.00)
    p_mcp.add_argument(
        "--max-concurrent",
        type=int,
        default=0,
        help="Max simultaneous in-flight MCP calls (0=unlimited)",
    )
    p_mcp.add_argument("--repeat-limit", type=int, default=3)
    p_mcp.add_argument("--oscillation-window", type=int, default=6)
    p_mcp.add_argument("--blocked-tools", default="", help="Comma-separated tool glob patterns to block")
    p_mcp.add_argument("--allowed-tools", default="", help="Optional comma-separated tool allowlist globs")
    p_mcp.add_argument("--mode", choices=("block", "warn", "observe"), default="block")
    p_mcp.add_argument(
        "--unknown-model-policy",
        choices=("error", "strict", "warn_conservative", "fallback_conservative"),
        default="error",
    )
    p_mcp.add_argument("--redact-logs", action="store_true", help="Redact secrets/tokens before writing JSONL logs")
    p_mcp.add_argument("--state-path", default=None, help="Optional JSON state file for crash recovery")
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
    p_wrap.add_argument(
        "--discover",
        action="store_true",
        help="Auto-discover Claude/Cursor/Windsurf/VS Code MCP configs",
    )
    p_wrap.add_argument("--guard-command", default="agent-cost-guard")
    p_wrap.add_argument("--max-steps", type=int, default=40)
    p_wrap.add_argument("--repeat-limit", type=int, default=3)
    p_wrap.add_argument("--oscillation-window", type=int, default=6)
    p_wrap.add_argument("--blocked-tools", default="", help="Comma-separated tool names to block")
    p_wrap.add_argument("--mode", choices=("block", "warn", "observe"), default="block")
    p_wrap.add_argument("--log-dir", default=None, help="Directory for per-server JSONL audit logs")
    p_wrap.add_argument("--servers", default="", help="Optional comma-separated server keys to wrap")
    p_wrap.add_argument(
        "--write",
        action="store_true",
        help="Write changes back to config file (default: stdout dry-run)",
    )
    p_wrap.add_argument("--backup", action="store_true", help="Create .bak copy when --write is set")
    p_wrap.set_defaults(func=_cmd_wrap_config)

    p_chook = sub.add_parser(
        "claude-hook",
        help="Evaluate a Claude Code PreToolUse/PostToolUse JSON hook payload from stdin",
    )
    p_chook.add_argument("--max-steps", type=int, default=80)
    p_chook.add_argument("--repeat-limit", type=int, default=3)
    p_chook.add_argument("--oscillation-window", type=int, default=6)
    p_chook.add_argument(
        "--max-usd",
        type=float,
        default=0.0,
        help="Optional live USD cap evaluated against transcript_path",
    )
    p_chook.add_argument("--blocked-tools", default="", help="Comma-separated tool glob patterns to block")
    p_chook.add_argument("--mode", choices=("block", "warn", "observe"), default="block")
    p_chook.add_argument("--redact-logs", action="store_true")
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
    p_ihook.add_argument("--mode", choices=("block", "warn", "observe"), default="block")
    p_ihook.add_argument("--log", default=None, help="Optional JSONL audit log path")
    p_ihook.add_argument(
        "--write",
        action="store_true",
        help="Write changes back to settings.json (default: stdout dry-run)",
    )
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

    p_doc = sub.add_parser(
        "doctor",
        help="Run a 1-second health check across MCP configs, Claude Code hooks, and past session logs",
    )
    p_doc.add_argument("--configs", nargs="*", help="Optional MCP config files to inspect")
    p_doc.add_argument("--settings", default=None, help="Optional Claude settings.json path to inspect")
    p_doc.add_argument("--session-paths", nargs="*", help="Optional session JSONL directories/files to scan")
    p_doc.add_argument("--skip-sessions", action="store_true", help="Skip scanning ~/.claude/projects sessions")
    p_doc.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_doc.set_defaults(func=_cmd_doctor)

    p_est = sub.add_parser(
        "estimate",
        help="Estimate LLM turn cost in USD or list all built-in 2026 model rates",
    )
    p_est.add_argument("model", nargs="?", help="Model name (e.g. gpt-5, claude-sonnet-4-6, gemini-2.5-flash)")
    p_est.add_argument("--input-tokens", type=int, default=10000, help="Input token count (default: 10000)")
    p_est.add_argument("--output-tokens", type=int, default=1000, help="Output token count (default: 1000)")
    p_est.add_argument("--cached-tokens", type=int, default=0, help="Cached input tokens (default: 0)")
    p_est.add_argument("--cache-write-tokens", type=int, default=0, help="Cache creation input tokens (default: 0)")
    p_est.add_argument(
        "--reasoning-tokens",
        type=int,
        default=0,
        help="Additional reasoning tokens billed at output rate",
    )
    p_est.add_argument("--modality", choices=("standard", "batch", "flex"), default="standard")
    p_est.add_argument(
        "--unknown-model-policy",
        choices=("error", "strict", "warn_conservative", "fallback_conservative"),
        default="error",
    )
    p_est.add_argument("--list-models", action="store_true", help="List all supported models and USD/1M rates")
    p_est.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_est.set_defaults(func=_cmd_estimate)

    p_sec = sub.add_parser(
        "scan-text",
        help="Inspect text (or '-' for stdin) for prompt injection, evasion, secrets, and PII",
    )
    p_sec.add_argument("text", help="Text payload to inspect, or '-' to read stdin")
    p_sec.add_argument("--threshold", type=float, default=0.60)
    p_sec.add_argument("--block-secrets", action="store_true")
    p_sec.add_argument("--detect-pii", action="store_true")
    p_sec.set_defaults(func=_cmd_scan_text)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
