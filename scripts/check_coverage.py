"""Zero-dependency exact AST-statement line coverage checker for AgentCostGuard."""

from __future__ import annotations

import ast
import pathlib
import sys
import trace
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CRITICAL_FILES = (
    "guard.py",
    "security.py",
    "pricing.py",
    "adapters.py",
    "integrations.py",
    "mcp_proxy.py",
    "claude_hooks.py",
    "mcp_server.py",
)


def _executable_lines(py_path: pathlib.Path) -> set[int]:
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(py_path))
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            # Ignore pure docstrings and TYPE_CHECKING blocks
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # Only count the def/class header line, not decorator/body spans
                lines.add(node.lineno)
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                lines.add(node.lineno)
                continue
            lines.add(node.lineno)
    return lines


def _run_suite() -> bool:
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    runner = unittest.TextTestRunner(verbosity=0)
    res = runner.run(suite)
    return res.wasSuccessful()


def main() -> int:
    tracer = trace.Trace(count=True, trace=False)
    ok = tracer.runfunc(_run_suite)
    if not ok:
        return 1
    results = tracer.results()

    pkg_dir = ROOT / "agent_cost_guard"
    crit_tot = 0
    crit_hit = 0
    all_tot = 0
    all_hit = 0

    for py in sorted(pkg_dir.glob("*.py")):
        exec_lines = _executable_lines(py)
        cov = {
            lineno
            for (fn, lineno), cnt in results.counts.items()
            if pathlib.Path(fn).resolve() == py.resolve() and cnt > 0
        }
        # In Python AST, multiline statements report lineno on start line; trace may hit any line of stmt
        hit_lines = exec_lines & cov
        tot = len(exec_lines)
        hit = len(hit_lines)
        all_tot += tot
        all_hit += hit
        if py.name in CRITICAL_FILES:
            crit_tot += tot
            crit_hit += hit
        pct = (hit / tot * 100.0) if tot else 100.0
        missed = sorted(exec_lines - cov)
        print(f"{py.name:20s}: {hit:4d}/{tot:4d} ({pct:5.1f}%) missed={missed[:15]}")

    crit_pct = (crit_hit / crit_tot * 100.0) if crit_tot else 100.0
    all_pct = (all_hit / all_tot * 100.0) if all_tot else 100.0
    print(f"CRITICAL ENGINE     : {crit_hit:4d}/{crit_tot:4d} ({crit_pct:5.1f}%)")
    print(f"TOTAL PACKAGE       : {all_hit:4d}/{all_tot:4d} ({all_pct:5.1f}%)")
    if "--min-critical" in sys.argv:
        idx = sys.argv.index("--min-critical")
        threshold = float(sys.argv[idx + 1])
        if crit_pct < threshold:
            print(f"FAIL: critical engine coverage {crit_pct:.1f}% < {threshold:.1f}%")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
