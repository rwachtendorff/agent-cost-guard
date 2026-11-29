"""Reproducible benchmark measuring token/cost savings and runtime overhead of agent-cost-guard."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_cost_guard import GuardConfig, GuardError, SessionGuard, estimate_cost_usd


def run_identical_loop_benchmark(model: str = "claude-3.7-sonnet", max_unprotected_steps: int = 40) -> dict:
    unprotected_cost = 0.0
    unprotected_tokens = 0
    for step in range(1, max_unprotected_steps + 1):
        tin = 6_000 + step * 1_200
        tout = 420
        unprotected_tokens += tin + tout
        unprotected_cost += estimate_cost_usd(model, tin, tout)

    guard = SessionGuard(
        session_id="bench-identical-loop",
        config=GuardConfig(max_cost_usd=5.0, max_steps=100, repeat_tool_threshold=3),
    )
    blocked_at = None
    reason = ""
    for step in range(1, max_unprotected_steps + 1):
        tin = 6_000 + step * 1_200
        tout = 420
        tool = "search_docs" if step == 1 else "fetch_url"
        args = {"q": "pricing"} if step == 1 else {"url": "https://api.example.com/status"}
        try:
            guard.record_turn(model=model, input_tokens=tin, output_tokens=tout, tool_name=tool, tool_args=args)
        except GuardError as exc:
            blocked_at = step
            reason = type(exc).__name__
            break

    saved_usd = round(unprotected_cost - guard.total_cost_usd, 4)
    pct_saved = round((saved_usd / unprotected_cost) * 100.0, 2)
    return {
        "scenario": "identical_retry_loop",
        "model": model,
        "unprotected_steps": max_unprotected_steps,
        "unprotected_tokens": unprotected_tokens,
        "unprotected_cost_usd": round(unprotected_cost, 4),
        "guarded_completed_steps": (blocked_at - 1) if blocked_at else guard.step_count,
        "blocked_at_step": blocked_at,
        "exception": reason,
        "guarded_tokens": guard.total_tokens,
        "guarded_cost_usd": round(guard.total_cost_usd, 4),
        "saved_usd": saved_usd,
        "cost_reduction_pct": pct_saved,
    }


def run_pingpong_benchmark(model: str = "gpt-4o", max_unprotected_steps: int = 30) -> dict:
    unprotected_cost = 0.0
    unprotected_tokens = 0
    for step in range(1, max_unprotected_steps + 1):
        tin = 5_000 + step * 900
        tout = 380
        unprotected_tokens += tin + tout
        unprotected_cost += estimate_cost_usd(model, tin, tout)

    guard = SessionGuard(
        session_id="bench-pingpong-loop",
        config=GuardConfig(max_cost_usd=5.0, max_steps=100, repeat_tool_threshold=3, oscillation_window=6),
    )
    blocked_at = None
    reason = ""
    for step in range(1, max_unprotected_steps + 1):
        tin = 5_000 + step * 900
        tout = 380
        tool = "read_index" if step % 2 == 1 else "query_cache"
        args = {"key": "A"} if step % 2 == 1 else {"key": "B"}
        try:
            guard.record_turn(model=model, input_tokens=tin, output_tokens=tout, tool_name=tool, tool_args=args)
        except GuardError as exc:
            blocked_at = step
            reason = type(exc).__name__
            break

    saved_usd = round(unprotected_cost - guard.total_cost_usd, 4)
    pct_saved = round((saved_usd / unprotected_cost) * 100.0, 2)
    return {
        "scenario": "ping_pong_oscillation",
        "model": model,
        "unprotected_steps": max_unprotected_steps,
        "unprotected_tokens": unprotected_tokens,
        "unprotected_cost_usd": round(unprotected_cost, 4),
        "guarded_completed_steps": (blocked_at - 1) if blocked_at else guard.step_count,
        "blocked_at_step": blocked_at,
        "exception": reason,
        "guarded_tokens": guard.total_tokens,
        "guarded_cost_usd": round(guard.total_cost_usd, 4),
        "saved_usd": saved_usd,
        "cost_reduction_pct": pct_saved,
    }


def run_latency_benchmark(iterations: int = 1000) -> dict:
    guard = SessionGuard(
        session_id="bench-overhead",
        config=GuardConfig(
            max_cost_usd=1000.0,
            max_total_tokens=100_000_000,
            max_steps=iterations + 10,
            repeat_tool_threshold=0,
            oscillation_window=0,
        ),
    )
    t0 = time.perf_counter_ns()
    for i in range(iterations):
        guard.record_turn(
            model="gemini-2.5-flash",
            input_tokens=1000,
            output_tokens=200,
            tool_name="step_tool",
            tool_args={"i": i},
            untrusted_text="Normal output without injection patterns.",
        )
    elapsed_ns = time.perf_counter_ns() - t0
    avg_us = round((elapsed_ns / iterations) / 1000.0, 2)
    return {
        "iterations": iterations,
        "total_ms": round(elapsed_ns / 1_000_000.0, 3),
        "avg_overhead_us_per_turn": avg_us,
    }


if __name__ == "__main__":
    results = {
        "identical_loop": run_identical_loop_benchmark(),
        "ping_pong": run_pingpong_benchmark(),
        "runtime_overhead": run_latency_benchmark(),
    }
    print(json.dumps(results, indent=2))
