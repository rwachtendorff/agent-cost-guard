"""Streaming, self-contained HTML audit dashboard generator for agent JSONL trace logs."""

from __future__ import annotations

import html
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, List, Set


def iter_jsonl_records(jsonl_path: str | Path) -> Iterator[Dict[str, Any]]:
    """Stream JSONL trace records with constant O(1) memory."""
    with open(jsonl_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
                if isinstance(rec, dict):
                    yield rec
            except json.JSONDecodeError:
                continue


def load_jsonl_records(jsonl_path: str | Path) -> List[Dict[str, Any]]:
    """Load JSONL records into a list (for small/medium traces)."""
    return list(iter_jsonl_records(jsonl_path))


def generate_html_report(
    jsonl_path: str | Path,
    output_html_path: str | Path,
    *,
    max_table_rows: int = 150,
) -> Path:
    """Compile a zero-dependency standalone HTML report via streaming aggregation."""
    total_cost = 0.0
    reported_provider_cost = 0.0
    estimated_mcp_cost = 0.0
    total_in = 0
    total_out = 0
    total_cached = 0
    total_reasoning = 0
    total_records = 0
    blocked_count = 0
    warn_count = 0
    sessions: Set[str] = set()
    by_model: Dict[str, float] = defaultdict(float)
    by_tool: Dict[str, int] = defaultdict(int)
    recent_rows: Deque[Dict[str, Any]] = deque(maxlen=max(10, max_table_rows))

    for r in iter_jsonl_records(jsonl_path):
        total_records += 1
        cost = float(r.get("cost_usd", 0.0) or 0.0)
        csource = str(r.get("cost_source") or "provider_usage")
        is_est = bool(r.get("is_estimated", False)) or csource == "mcp_traffic_estimate"
        tin = int(r.get("input_tokens", 0) or 0)
        tout = int(r.get("output_tokens", 0) or 0)
        tcached = int(r.get("cached_input_tokens", 0) or 0)
        treason = int(r.get("reasoning_tokens", 0) or 0)
        status = str(r.get("status", "ok") or "ok")

        total_cost += cost
        if is_est:
            estimated_mcp_cost += cost
        elif csource in ("provider_usage", "explicit"):
            reported_provider_cost += cost
        total_in += tin
        total_out += tout
        total_cached += tcached
        total_reasoning += treason
        sessions.add(str(r.get("session_id", "unknown")))
        by_model[str(r.get("model", "unknown"))] += cost
        if r.get("tool_name"):
            by_tool[str(r["tool_name"])] += 1
        if status.startswith("blocked_"):
            blocked_count += 1
        elif status.startswith("warn_") or status.startswith("observe_"):
            warn_count += 1
        recent_rows.append(r)

    model_rows = "\n".join(
        f"<tr><td>{html.escape(m)}</td><td>${c:.6f}</td></tr>"
        for m, c in sorted(by_model.items(), key=lambda kv: -kv[1])
    ) or '<tr><td colspan="2">No model turns recorded</td></tr>'

    tool_rows = "\n".join(
        f"<tr><td>{html.escape(t)}</td><td>{cnt}</td></tr>"
        for t, cnt in sorted(by_tool.items(), key=lambda kv: -kv[1])
    ) or '<tr><td colspan="2">No tool calls recorded</td></tr>'

    def _row_class(status: str) -> str:
        if status.startswith("blocked_"):
            return "alert"
        if status.startswith(("warn_", "observe_")):
            return "warn"
        return ""

    event_rows = "\n".join(
        f'<tr class="{_row_class(str(r.get("status", "")))}">'
        f"<td>{html.escape(str(r.get('session_id', '')))}</td>"
        f"<td>{int(r.get('step_index', 0))}</td>"
        f"<td>{html.escape(str(r.get('model', '')))}</td>"
        f"<td>{html.escape(str(r.get('tool_name') or '-'))}</td>"
        f"<td>{int(r.get('input_tokens', 0)) + int(r.get('output_tokens', 0)):,}</td>"
        f"<td>${float(r.get('cost_usd', 0.0)):.6f}</td>"
        f"<td>{html.escape(str(r.get('status', 'ok')))}</td>"
        f"<td>{html.escape(str(r.get('note', '')))}</td>"
        f"</tr>"
        for r in recent_rows
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AgentCostGuard Audit Report</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #f6f8fb; color: #1d2430; margin: 0; padding: 28px;
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
  .sub {{ color: #5b6677; font-size: 13px; margin-bottom: 22px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 22px; }}
  .card {{ background: #fff; border: 1px solid #dfe5ee; border-radius: 8px; padding: 14px 16px; }}
  .label {{ font-size: 12px; color: #5b6677; text-transform: uppercase; letter-spacing: 0.04em; }}
  .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .val.warn {{ color: #b42318; }}
  .cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 22px; }}
  table {{
    width: 100%; border-collapse: collapse; background: #fff;
    border: 1px solid #dfe5ee; border-radius: 8px; overflow: hidden; font-size: 13px;
  }}
  th, td {{ text-align: left; padding: 9px 12px; border-bottom: 1px solid #edf1f6; }}
  th {{ background: #f0f4fa; color: #2b5797; font-weight: 600; }}
  tr.alert {{ background: #fff3f2; color: #912018; font-weight: 500; }}
  tr.warn {{ background: #fffaeb; color: #93370d; font-weight: 500; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>AgentCostGuard — Execution, FinOps &amp; Security Audit</h1>
  <div class="sub">
    Source: {html.escape(str(jsonl_path))} · Sessions: {len(sessions)} ·
    Cached tokens: {total_cached:,} · Reasoning tokens: {total_reasoning:,} ·
    Warn/Observe events: {warn_count} · Estimated/Fallback MCP cost: ${estimated_mcp_cost:.4f}
  </div>
  <div class="grid">
    <div class="card">
      <div class="label">Provider-Reported Spend</div>
      <div class="val">${reported_provider_cost:.4f}</div>
    </div>
    <div class="card"><div class="label">Total Tokens</div><div class="val">{total_in + total_out:,}</div></div>
    <div class="card"><div class="label">Recorded Steps</div><div class="val">{total_records:,}</div></div>
    <div class="card">
      <div class="label">Blocked Loops / Alerts</div>
      <div class="val {'warn' if blocked_count else ''}">{blocked_count}</div>
    </div>
  </div>
  <div class="cols">
    <div>
      <table><thead><tr><th>Model</th><th>Spend (USD)</th></tr></thead><tbody>{model_rows}</tbody></table>
    </div>
    <div>
      <table><thead><tr><th>Tool</th><th>Invocations</th></tr></thead><tbody>{tool_rows}</tbody></table>
    </div>
  </div>
  <table>
    <thead><tr><th>Session</th><th>Step</th><th>Model</th><th>Tool</th><th>Tokens</th><th>Cost</th><th>Status</th><th>Note</th></tr></thead>
    <tbody>{event_rows}</tbody>
  </table>
</div>
</body>
</html>
"""
    out = Path(output_html_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out
