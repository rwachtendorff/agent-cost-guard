"""Retrospective audit scanner for Claude Code & AgentCostGuard JSONL session transcripts."""

from __future__ import annotations

import json
import tempfile
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Tuple

from .guard import _normalize_signature, _quasi_signature
from .pricing import estimate_cost_usd
from .report_html import generate_html_report


def discover_claude_session_files(base_dir: Optional[Path] = None, limit: int = 50) -> List[Path]:
    """Find Claude Code project session JSONL transcripts under ~/.claude/projects."""
    root = base_dir or (Path.home() / ".claude" / "projects")
    if not root.exists():
        return []
    files = [p for p in root.rglob("*.jsonl") if p.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[: max(1, limit)]


def _safe_estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> Tuple[float, bool]:
    try:
        return (
            estimate_cost_usd(
                model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_tokens,
                cache_write_tokens=cache_write_tokens,
            ),
            True,
        )
    except KeyError:
        return 0.0, False


def _extract_turns_from_record(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalize either an AgentCostGuard trace record or a Claude Code JSONL transcript line."""
    # 1. AgentCostGuard native trace format
    if "step_index" in rec and ("model" in rec or "cost_usd" in rec):
        return [
            {
                "model": str(rec.get("model") or "unknown"),
                "input_tokens": int(rec.get("input_tokens") or 0),
                "output_tokens": int(rec.get("output_tokens") or 0),
                "cached_tokens": int(rec.get("cached_input_tokens") or 0),
                "cache_write_tokens": 0,
                "explicit_cost": float(rec["cost_usd"]) if rec.get("cost_usd") is not None else None,
                "tool_name": rec.get("tool_name"),
                "tool_args": None,
                "tool_signature": rec.get("tool_signature"),
                "quasi_signature": rec.get("tool_signature"),
                "timestamp": rec.get("timestamp_utc") or 0.0,
            }
        ]

    # 2. Claude Code session transcript line (type == "assistant" with message.usage / tool_use)
    msg = rec.get("message")
    if rec.get("type") == "assistant" and isinstance(msg, dict):
        model = str(msg.get("model") or rec.get("model") or "unknown")
        raw_usage = msg.get("usage")
        usage: Dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        in_tok = int(usage.get("input_tokens") or 0)
        cache_read = int(usage.get("cache_read_input_tokens") or 0)
        cache_create = int(usage.get("cache_creation_input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        total_in = in_tok + cache_read + cache_create

        content = msg.get("content")
        tool_calls: List[Tuple[str, Any]] = []
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tname = str(block.get("name") or "unknown_tool")
                    targs = block.get("input") if "input" in block else {}
                    tool_calls.append((tname, targs))

        if not tool_calls:
            if total_in == 0 and out_tok == 0:
                return []
            return [
                {
                    "model": model,
                    "input_tokens": total_in,
                    "output_tokens": out_tok,
                    "cached_tokens": cache_read,
                    "cache_write_tokens": cache_create,
                    "explicit_cost": None,
                    "tool_name": None,
                    "tool_args": None,
                    "tool_signature": None,
                    "quasi_signature": None,
                    "timestamp": rec.get("timestamp") or 0.0,
                }
            ]

        turns: List[Dict[str, Any]] = []
        for idx, (tname, targs) in enumerate(tool_calls):
            turns.append(
                {
                    "model": model,
                    "input_tokens": total_in if idx == 0 else 0,
                    "output_tokens": out_tok if idx == 0 else 0,
                    "cached_tokens": cache_read if idx == 0 else 0,
                    "cache_write_tokens": cache_create if idx == 0 else 0,
                    "explicit_cost": None,
                    "tool_name": tname,
                    "tool_args": targs,
                    "tool_signature": _normalize_signature(tname, targs),
                    "quasi_signature": _quasi_signature(tname, targs),
                    "timestamp": rec.get("timestamp") or 0.0,
                }
            )
        return turns

    return []


def compute_transcript_spend_usd(jsonl_path: str | Path) -> Dict[str, Any]:
    """Compute cumulative USD spend and token counts from a Claude Code or AgentCostGuard JSONL."""
    p = Path(jsonl_path).expanduser()
    total_cost = 0.0
    total_in = 0
    total_out = 0
    total_cached = 0
    total_cache_write = 0
    seen_event_ids: set[str] = set()
    if not p.is_file():
        return {
            "cost_usd": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
            "cache_write_tokens": 0,
        }

    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            ev_id = rec.get("event_id") or (
                rec.get("message", {}).get("id") if isinstance(rec.get("message"), dict) else None
            )
            if isinstance(ev_id, str) and ev_id:
                if ev_id in seen_event_ids:
                    continue
                seen_event_ids.add(ev_id)
            for turn in _extract_turns_from_record(rec):
                tin = int(turn["input_tokens"])
                tout = int(turn["output_tokens"])
                tcached = int(turn["cached_tokens"])
                twrite = int(turn["cache_write_tokens"])
                if turn["explicit_cost"] is not None:
                    step_cost = float(turn["explicit_cost"])
                else:
                    step_cost, _ = _safe_estimate_cost(turn["model"], tin, tout, tcached, twrite)
                total_in += tin
                total_out += tout
                total_cached += tcached
                total_cache_write += twrite
                total_cost += step_cost

    return {
        "cost_usd": round(total_cost, 6),
        "input_tokens": total_in,
        "output_tokens": total_out,
        "cached_tokens": total_cached,
        "cache_write_tokens": total_cache_write,
    }


def scan_session_jsonl(
    jsonl_path: str | Path,
    repeat_limit: int = 3,
    oscillation_window: int = 6,
) -> Dict[str, Any]:
    """Analyze a single session JSONL file for spend, tool loops, and potential savings."""
    p = Path(jsonl_path).expanduser()
    recent_sigs: Deque[str] = deque(maxlen=max(12, oscillation_window * 2))
    recent_quasi: Deque[str] = deque(maxlen=max(12, repeat_limit * 2))
    total_cost = 0.0
    reported_provider_cost = 0.0
    estimated_cost = 0.0
    total_in = 0
    total_out = 0
    total_cached = 0
    steps = 0
    first_loop_step: Optional[int] = None
    cost_before_first_loop = 0.0
    loop_events: List[Dict[str, Any]] = []
    by_model: Dict[str, float] = defaultdict(float)
    by_tool: Dict[str, int] = defaultdict(int)
    unknown_models: List[str] = []
    normalized_records: List[Dict[str, Any]] = []
    seen_event_ids: set[str] = set()

    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue

            ev_id = rec.get("event_id")
            if isinstance(ev_id, str) and ev_id:
                if ev_id in seen_event_ids:
                    continue
                seen_event_ids.add(ev_id)

            for turn in _extract_turns_from_record(rec):
                steps += 1
                model = turn["model"]
                tin = int(turn["input_tokens"])
                tout = int(turn["output_tokens"])
                tcached = int(turn["cached_tokens"])
                twrite = int(turn["cache_write_tokens"])
                csource = str(rec.get("cost_source") or "provider_usage")
                is_est = bool(rec.get("is_estimated", False)) or csource == "mcp_traffic_estimate"
                if turn["explicit_cost"] is not None:
                    step_cost = float(turn["explicit_cost"])
                else:
                    step_cost, known = _safe_estimate_cost(model, tin, tout, tcached, twrite)
                    if not known and model != "unknown" and model not in unknown_models:
                        unknown_models.append(model)

                total_in += tin
                total_out += tout
                total_cached += tcached
                total_cost += step_cost
                if is_est:
                    estimated_cost += step_cost
                elif csource in ("provider_usage", "explicit"):
                    reported_provider_cost += step_cost
                by_model[model] += step_cost

                tname = turn["tool_name"]
                sig = turn["tool_signature"]
                qsig = turn["quasi_signature"]
                status = "ok"
                note = ""

                if tname:
                    by_tool[str(tname)] += 1
                if sig:
                    recent_sigs.append(sig)
                    if qsig:
                        recent_quasi.append(qsig)
                    tail = list(recent_sigs)[-repeat_limit:]
                    loop_reason = None
                    if len(tail) == repeat_limit and len(set(tail)) == 1:
                        loop_reason = f"identical_repeat_x{repeat_limit}:{tname}"
                    elif len(recent_sigs) >= oscillation_window:
                        win = list(recent_sigs)[-oscillation_window:]
                        if len(set(win)) == 2 and all(
                            win[i] == win[i % 2] for i in range(len(win))
                        ):
                            loop_reason = f"ping_pong_oscillation:{tname}"
                    if loop_reason is None:
                        slist = list(recent_sigs)
                        for period in (3, 4):
                            needed = period * 2
                            if len(slist) >= needed:
                                seg = slist[-needed:]
                                unit = seg[:period]
                                if len(set(unit)) == period and all(seg[i] == unit[i % period] for i in range(needed)):
                                    loop_reason = f"cycle_period_{period}:{tname}"
                                    break
                    if loop_reason is None and len(recent_quasi) >= max(4, repeat_limit + 1):
                        qtail = list(recent_quasi)[-max(4, repeat_limit + 1):]
                        if len(set(qtail)) == 1:
                            loop_reason = f"quasi_identical_retry:{tname}"

                    if loop_reason:
                        status = "blocked_tool"
                        note = loop_reason
                        loop_events.append(
                            {
                                "step_index": steps,
                                "tool_name": tname,
                                "reason": loop_reason,
                            }
                        )
                        if first_loop_step is None:
                            first_loop_step = steps
                            cost_before_first_loop = total_cost - step_cost
                        recent_sigs.clear()
                        recent_quasi.clear()

                normalized_records.append(
                    {
                        "session_id": p.stem,
                        "step_index": steps,
                        "timestamp_utc": 0.0,
                        "model": model,
                        "input_tokens": tin,
                        "output_tokens": tout,
                        "cached_input_tokens": tcached,
                        "cost_usd": round(step_cost, 6),
                        "cumulative_cost_usd": round(total_cost, 6),
                        "tool_name": tname,
                        "tool_signature": sig,
                        "status": status,
                        "note": note,
                    }
                )

    potential_savings = (
        max(0.0, total_cost - cost_before_first_loop)
        if first_loop_step is not None
        else 0.0
    )

    return {
        "path": str(p),
        "session_id": p.stem,
        "steps": steps,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "cached_tokens": total_cached,
        "total_cost_usd": round(total_cost, 6),
        "reported_provider_cost_usd": round(reported_provider_cost, 6),
        "estimated_mcp_cost_usd": round(estimated_cost, 6),
        "first_loop_step": first_loop_step,
        "potential_savings_usd": round(potential_savings, 6),
        "loop_events_count": len(loop_events),
        "loop_events": loop_events,
        "by_model_usd": {k: round(v, 6) for k, v in sorted(by_model.items(), key=lambda kv: -kv[1])},
        "top_tools": dict(sorted(by_tool.items(), key=lambda kv: -kv[1])[:10]),
        "unknown_models": unknown_models,
        "_normalized_records": normalized_records,
    }


def scan_claude_sessions(
    paths: Optional[Iterable[str | Path]] = None,
    repeat_limit: int = 3,
    oscillation_window: int = 6,
    limit: int = 50,
    html_out: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Scan multiple session JSONL files or directories and optionally build an HTML audit report."""
    target_files: List[Path] = []
    if paths:
        for item in paths:
            p = Path(item).expanduser()
            if p.is_dir():
                target_files.extend(discover_claude_session_files(base_dir=p, limit=limit))
            elif p.is_file():
                target_files.append(p)
    else:
        target_files = discover_claude_session_files(limit=limit)

    sessions: List[Dict[str, Any]] = []
    all_records: List[Dict[str, Any]] = []
    total_spend = 0.0
    total_savings = 0.0
    total_loops = 0

    for fp in target_files[:limit]:
        res = scan_session_jsonl(
            fp,
            repeat_limit=repeat_limit,
            oscillation_window=oscillation_window,
        )
        records = res.pop("_normalized_records")
        if html_out is not None:
            all_records.extend(records)
        total_spend += res["total_cost_usd"]
        total_savings += res["potential_savings_usd"]
        total_loops += res["loop_events_count"]
        sessions.append(res)

    report_path: Optional[str] = None
    if html_out is not None:
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
            for rec in all_records:
                tf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            tmp_jsonl = Path(tf.name)
        try:
            out_p = generate_html_report(tmp_jsonl, html_out)
            report_path = str(out_p)
        finally:
            if tmp_jsonl.exists():
                tmp_jsonl.unlink()

    return {
        "sessions_scanned": len(sessions),
        "total_cost_usd": round(total_spend, 6),
        "potential_savings_usd": round(total_savings, 6),
        "total_loop_events": total_loops,
        "html_report": report_path,
        "sessions": sessions,
    }
