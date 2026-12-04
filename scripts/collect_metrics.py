#!/usr/bin/env python3
"""Zero-dependency daily metrics collector for AgentCostGuard (runs in GitHub Actions or locally)."""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = "rwachtendorff/agent-cost-guard"
TRACKED_ITEMS = [
    ("pr", "InftyAI/Awesome-LLMOps/pulls/760"),
    ("pr", "tensorchord/Awesome-LLMOps/pulls/1320"),
    ("pr", "punkpeye/awesome-mcp-servers/pulls/21183"),
    ("pr", "Jenqyang/Awesome-AI-Agents/pulls/882"),
    ("pr", "TensorBlock/awesome-mcp-servers/pulls/7882"),
    ("issue", "slavakurilyak/awesome-ai-agents/issues/1142"),
]


def _validate_https_url(url: str) -> str:
    if any(ch in url for ch in ("\r", "\n")):
        raise ValueError(f"Control characters are not permitted in URL: {url!r}")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Only valid https:// URLs with a host are permitted, got: {url!r}")
    return url


class _HTTPSOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        _validate_https_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_HTTPS_OPENER = urllib.request.build_opener(_HTTPSOnlyRedirectHandler())


def http_json(url: str, headers: dict[str, str] | None = None) -> tuple[int, object]:
    safe_url = _validate_https_url(url)
    req = urllib.request.Request(  # noqa: S310
        safe_url, headers=headers or {"User-Agent": "agent-cost-guard-metrics"}
    )
    try:
        # Scheme, host, and redirects strictly restricted to https:// via _HTTPS_OPENER
        with _HTTPS_OPENER.open(req, timeout=20) as resp:  # noqa: S310
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, {"error": exc.read().decode("utf-8", errors="replace")[:300]}
    except Exception as exc:
        return 0, {"error": str(exc)}


def http_text(url: str) -> tuple[int, str]:
    safe_url = _validate_https_url(url)
    req = urllib.request.Request(safe_url, headers={"User-Agent": "Mozilla/5.0"})  # noqa: S310
    try:
        # Scheme, host, and redirects strictly restricted to https:// via _HTTPS_OPENER
        with _HTTPS_OPENER.open(req, timeout=20) as resp:  # noqa: S310
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, ""
    except Exception:
        return 0, ""


def collect(gh_token: str | None) -> dict:
    now = datetime.now(timezone.utc)
    gh_headers = {"Accept": "application/vnd.github+json", "User-Agent": "agent-cost-guard-metrics"}
    if gh_token:
        gh_headers["Authorization"] = f"Bearer {gh_token}"

    _, repo_data = http_json(f"https://api.github.com/repos/{REPO}", gh_headers)
    v_code, views_data = http_json(f"https://api.github.com/repos/{REPO}/traffic/views", gh_headers)
    c_code, clones_data = http_json(f"https://api.github.com/repos/{REPO}/traffic/clones", gh_headers)
    _, refs_data = http_json(f"https://api.github.com/repos/{REPO}/traffic/popular/referrers", gh_headers)
    _, releases_data = http_json(f"https://api.github.com/repos/{REPO}/releases?per_page=25", gh_headers)

    rel_dl_total = 0
    latest_tag = None
    latest_dl = 0
    if isinstance(releases_data, list):
        for i, rel in enumerate(releases_data):
            dl = sum(int(a.get("download_count", 0)) for a in rel.get("assets", []))
            rel_dl_total += dl
            if i == 0:
                latest_tag = rel.get("tag_name")
                latest_dl = dl

    tracked = {}
    for kind, path in TRACKED_ITEMS:
        st, d = http_json(f"https://api.github.com/repos/{path}", gh_headers)
        if isinstance(d, dict):
            tracked[path] = {
                "kind": kind,
                "status_code": st,
                "state": d.get("state"),
                "merged": bool(d.get("merged")) if kind == "pr" else None,
            }

    _, pypi_meta = http_json("https://pypi.org/pypi/agent-cost-guard/json")
    _, pypi_recent = http_json("https://pypistats.org/api/packages/agent-cost-guard/recent")
    _, pypi_overall = http_json("https://pypistats.org/api/packages/agent-cost-guard/overall")

    pypi_no_mirrors = 0
    pypi_with_mirrors = 0
    if isinstance(pypi_overall, dict):
        for row in pypi_overall.get("data", []):
            if row.get("category") == "without_mirrors":
                pypi_no_mirrors += int(row.get("downloads", 0))
            elif row.get("category") == "with_mirrors":
                pypi_with_mirrors += int(row.get("downloads", 0))

    at_code, at_html = http_text("https://agenttested.ai/tools/agent-cost-guard")
    at_score = None
    at_ver = None
    if at_code == 200:
        m_s = re.search(r"Score\s*(\d+/10)", at_html)
        m_v = re.search(r"PyPI lists\s*([0-9]+\.[0-9]+\.[0-9]+)", at_html)
        at_score = m_s.group(1) if m_s else None
        at_ver = m_v.group(1) if m_v else None

    return {
        "timestamp_utc": now.isoformat(),
        "date_utc": now.strftime("%Y-%m-%d"),
        "pypi_version": pypi_meta.get("info", {}).get("version") if isinstance(pypi_meta, dict) else None,
        "pypi_last_day": pypi_recent.get("data", {}).get("last_day", 0) if isinstance(pypi_recent, dict) else 0,
        "pypi_last_week": pypi_recent.get("data", {}).get("last_week", 0) if isinstance(pypi_recent, dict) else 0,
        "pypi_total_without_mirrors": pypi_no_mirrors,
        "pypi_total_with_mirrors": pypi_with_mirrors,
        "github_stars": repo_data.get("stargazers_count", 0) if isinstance(repo_data, dict) else 0,
        "github_forks": repo_data.get("forks_count", 0) if isinstance(repo_data, dict) else 0,
        "github_open_issues": repo_data.get("open_issues_count", 0) if isinstance(repo_data, dict) else 0,
        "github_views_14d": views_data.get("count", 0) if v_code == 200 and isinstance(views_data, dict) else None,
        "github_views_uniques_14d": (
            views_data.get("uniques", 0) if v_code == 200 and isinstance(views_data, dict) else None
        ),
        "github_clones_14d": clones_data.get("count", 0) if c_code == 200 and isinstance(clones_data, dict) else None,
        "github_clones_uniques_14d": (
            clones_data.get("uniques", 0) if c_code == 200 and isinstance(clones_data, dict) else None
        ),
        "github_referrers": refs_data if isinstance(refs_data, list) else [],
        "github_latest_tag": latest_tag,
        "github_latest_release_downloads": latest_dl,
        "github_total_release_downloads": rel_dl_total,
        "tracked_submissions": tracked,
        "agenttested_score": at_score,
        "agenttested_version": at_ver,
    }


def write_outputs(snapshot: dict, out_dir: Path) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "metrics_daily.jsonl"
    dash_path = out_dir / "DASHBOARD.md"
    sales_path = out_dir / "sales_ledger.json"

    if not sales_path.exists():
        sales_path.write_text(json.dumps({"entries": []}, indent=2) + "\n", encoding="utf-8")
    sales_entries = json.loads(sales_path.read_text(encoding="utf-8")).get("entries", [])
    paid_customers = len(sales_entries)
    gross_usd = round(sum(float(x.get("gross_usd", 0.0)) for x in sales_entries), 2)
    snapshot["paid_customers"] = paid_customers
    snapshot["gross_revenue_usd"] = gross_usd

    rows = []
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    rows = [r for r in rows if r.get("date_utc") != snapshot["date_utc"]]
    rows.append(snapshot)
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    lines = [
        "# AgentCostGuard Daily Commercial & Adoption Dashboard",
        "",
        (
            f"**Updated (UTC):** `{snapshot['timestamp_utc']}` | **PyPI:** `{snapshot['pypi_version']}` | "
            f"**AgentTested:** `{snapshot['agenttested_score']}` (`v{snapshot['agenttested_version']}`)"
        ),
        "",
        f"- **Paying Customers:** `{paid_customers} / 5` (`${gross_usd:.2f} USD` gross)",
        (
            f"- **PyPI Downloads (no mirrors):** `{snapshot['pypi_total_without_mirrors']}` total "
            f"(`{snapshot['pypi_last_day']}` last day)"
        ),
        (
            f"- **GitHub Release Downloads:** `{snapshot['github_total_release_downloads']}` total "
            f"(`{snapshot['github_latest_tag']}`: `{snapshot['github_latest_release_downloads']}`)"
        ),
        (
            f"- **GitHub Traffic (14d):** `{snapshot['github_views_14d']}` views "
            f"(`{snapshot['github_views_uniques_14d']}` unique) · `{snapshot['github_clones_14d']}` clones "
            f"(`{snapshot['github_clones_uniques_14d']}` unique)"
        ),
        (
            f"- **GitHub Community:** `{snapshot['github_stars']}` stars · "
            f"`{snapshot['github_forks']}` forks · `{snapshot['github_open_issues']}` open issues"
        ),
        "",
        "## Tracked External PRs & Submissions",
    ]
    for item, st in snapshot["tracked_submissions"].items():
        lines.append(f"- `{item}`: `{st.get('state')}` (merged={st.get('merged')})")

    lines.extend([
        "",
        "## Daily History",
        "| Date UTC | PyPI (no mirrors) | Last Day | Release DL | GH Views (Uniques) | GH Stars | Paid | Revenue USD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rows[-30:]:
        lines.append(
            f"| {r['date_utc']} | {r['pypi_total_without_mirrors']} | {r.get('pypi_last_day', 0)} | "
            f"{r['github_total_release_downloads']} | "
            f"{r.get('github_views_14d')} ({r.get('github_views_uniques_14d')}) | "
            f"{r['github_stars']} | {r.get('paid_customers', 0)} | ${r.get('gross_revenue_usd', 0.0):.2f} |"
        )

    md_text = "\n".join(lines) + "\n"
    dash_path.write_text(md_text, encoding="utf-8")
    return md_text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=".")
    args = parser.parse_args()
    token = os.environ.get("METRICS_GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    snap = collect(token)
    md_text = write_outputs(snap, Path(args.out_dir))
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as fh:
            fh.write(md_text)
    print(json.dumps(snap, indent=2))


if __name__ == "__main__":
    main()
