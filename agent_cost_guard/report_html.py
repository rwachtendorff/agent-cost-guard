"""Self-contained HTML audit dashboard generator for agent JSONL trace logs."""

from __future__ import annotations

import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


def load_jsonl_records(jsonl_path: str | Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            records.append(json.loads(raw))
    return records


def generate_html_report(jsonl_path: str | Path, output_html_path: str | Path) -> Path:
    """Compile a zero-dependency standalone HTML report from agent_cost_guard JSONL logs."""
    records = load_jsonl_records(jsonl_path)
    total_cost = sum(float(r.get("cost_usd", 0.0)) for r in records)
    total_in = sum(int(r.get("input_tokens", 0)) for r in records)
    total_out = sum(int(r.get("output_tokens", 0)) for r in records)
    blocked = [r for r in records if str(r.get("status", "ok")).startswith("blocked_")]
    sessions = sorted({str(r.get("session_id", "unknown")) for r in records})

    by_model: Dict[str, float] = defaultdict(float)
    by_tool: Dict[str, int] = defaultdict(int)
    for r in records:
        by_model[str(r.get("model", "unknown"))] += float(r.get("cost_usd", 0.0))
        if r.get("tool_name"):
            by_tool[str(r["tool_name"])] += 1

    model_rows = "\n".join(
        f"<tr><td>{html.escape(m)}</td><td>${c:.6f}</td></tr>"
        for m, c in sorted(by_model.items(), key=lambda kv: -kv[1])
    ) or '<tr><td colspan="2">No model turns recorded</td></tr>'

    tool_rows = "\n".join(
        f"<tr><td>{html.escape(t)}</td><td>{cnt}</td></tr>"
        for t, cnt in sorted(by_tool.items(), key=lambda kv: -kv[1])
    ) or '<tr><td colspan="2">No tool calls recorded</td></tr>'

    event_rows = "\n".join(
        f"<tr class=\"{'alert' if str(r.get('status','')).startswith('blocked_') else ''}\">"
        f"<td>{html.escape(str(r.get('session_id', '')))}</td>"
        f"<td>{int(r.get('step_index', 0))}</td>"
        f"<td>{html.escape(str(r.get('model', '')))}</td>"
        f"<td>{html.escape(str(r.get('tool_name') or '-'))}</td>"
        f"<td>{int(r.get('input_tokens', 0)) + int(r.get('output_tokens', 0)):,}</td>"
        f"<td>${float(r.get('cost_usd', 0.0)):.6f}</td>"
        f"<td>{html.escape(str(r.get('status', 'ok')))}</td>"
        f"<td>{html.escape(str(r.get('note', '')))}</td>"
        f"</tr>"
        for r in records[-100:]
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AgentCostGuard Audit Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f6f8fb; color: #1d2430; margin: 0; padding: 28px; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
  .sub {{ color: #5b6677; font-size: 13px; margin-bottom: 22px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 22px; }}
  .card {{ background: #fff; border: 1px solid #dfe5ee; border-radius: 8px; padding: 14px 16px; }}
  .label {{ font-size: 12px; color: #5b6677; text-transform: uppercase; letter-spacing: 0.04em; }}
  .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .val.warn {{ color: #b42318; }}
  .cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 22px; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #dfe5ee; border-radius: 8px; overflow: hidden; font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 12px; border-bottom: 1px solid #edf1f6; }}
  th {{ background: #f0f4fa; color: #2b5797; font-weight: 600; }}
  tr.alert {{ background: #fff3f2; color: #912018; font-weight: 500; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>AgentCostGuard — Execution &amp; Cost Audit</h1>
  <div class="sub">Source: {html.escape(str(jsonl_path))} · Sessions analyzed: {len(sessions)}</div>
  <div class="grid">
    <div class="card"><div class="label">Total Spend</div><div class="val">${total_cost:.4f}</div></div>
    <div class="card"><div class="label">Total Tokens</div><div class="val">{total_in + total_out:,}</div></div>
    <div class="card"><div class="label">Recorded Steps</div><div class="val">{len(records)}</div></div>
    <div class="card"><div class="label">Blocked Loops / Alerts</div><div class="val {'warn' if blocked else ''}">{len(blocked)}</div></div>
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
