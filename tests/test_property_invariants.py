"""Property-based invariant tests using Hypothesis (NES Testing Standard Section 2).

Validates mathematical, financial conservation, idempotency, and security invariants
across pricing, transactional FinOps ledger, and text/policy security engines.
"""

from __future__ import annotations

import math
import unittest

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st

    HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover - optional dev dependency in stdlib-only unittest runs
    HAS_HYPOTHESIS = False

from agent_cost_guard import (
    BudgetExceededError,
    GuardConfig,
    PolicyRule,
    SessionGuard,
    SharedBudgetPool,
    authorize_tool_call,
    estimate_cost_usd,
    normalize_untrusted_text,
    redact_sensitive_data,
)


if HAS_HYPOTHESIS:

    class TestPropertyInvariants(unittest.TestCase):
        @given(
            in_tok=st.integers(min_value=0, max_value=2_000_000),
            out_tok=st.integers(min_value=0, max_value=2_000_000),
            extra_in=st.integers(min_value=0, max_value=500_000),
            extra_out=st.integers(min_value=0, max_value=500_000),
            model=st.sampled_from(["gpt-4o", "gpt-4o-mini", "claude-3.7-sonnet", "gemini-2.5-flash", "deepseek-chat"]),
        )
        @settings(max_examples=100, deadline=None)
        def test_pricing_non_negative_and_monotonic(
            self,
            in_tok: int,
            out_tok: int,
            extra_in: int,
            extra_out: int,
            model: str,
        ) -> None:
            base = estimate_cost_usd(model, in_tok, out_tok)
            higher = estimate_cost_usd(model, in_tok + extra_in, out_tok + extra_out)
            self.assertGreaterEqual(base, 0.0)
            self.assertTrue(math.isfinite(base))
            self.assertGreaterEqual(higher + 1e-12, base)

        @given(
            in_tok=st.integers(min_value=1, max_value=1_000_000),
            cached_ratio=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
            out_tok=st.integers(min_value=0, max_value=500_000),
        )
        @settings(max_examples=80, deadline=None)
        def test_cached_reads_and_batch_never_exceed_standard_cost(
            self,
            in_tok: int,
            cached_ratio: float,
            out_tok: int,
        ) -> None:
            cached = int(in_tok * cached_ratio)
            std_no_cache = estimate_cost_usd("gpt-4o", in_tok, out_tok, cached_input_tokens=0)
            std_cached = estimate_cost_usd("gpt-4o", in_tok, out_tok, cached_input_tokens=cached)
            batch_cost = estimate_cost_usd("gpt-4o", in_tok, out_tok, modality="batch")
            self.assertLessEqual(std_cached, std_no_cache + 1e-9)
            self.assertLessEqual(batch_cost, std_no_cache + 1e-9)

        @given(
            cap=st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
            turns=st.lists(
                st.tuples(
                    st.integers(min_value=10, max_value=50_000),
                    st.integers(min_value=10, max_value=10_000),
                    st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
                    st.booleans(),
                ),
                min_size=1,
                max_size=25,
            ),
        )
        @settings(max_examples=60, deadline=None)
        def test_preventive_reservations_never_exceed_cap_and_conserve_reservations(
            self,
            cap: float,
            turns: list[tuple[int, int, float, bool]],
        ) -> None:
            pool = SharedBudgetPool(max_cost_usd=cap, max_total_tokens=10_000_000)
            guard = SessionGuard(
                "prop-session",
                GuardConfig(max_cost_usd=cap, max_total_tokens=10_000_000, max_steps=100),
                shared_pool=pool,
            )
            for idx, (in_tok, out_tok, actual_ratio, should_commit) in enumerate(turns):
                try:
                    res = guard.reserve_budget(
                        "gpt-4o-mini",
                        estimated_input_tokens=in_tok,
                        max_output_tokens=out_tok,
                    )
                except BudgetExceededError:
                    continue
                if should_commit:
                    actual_out = int(out_tok * actual_ratio)
                    guard.commit_reservation(
                        res.reservation_id,
                        model="gpt-4o-mini",
                        input_tokens=in_tok,
                        output_tokens=actual_out,
                        event_id=f"ev-{idx}",
                    )
                    # Duplicate delivery with same event_id must be strictly idempotent
                    before = guard.total_cost_usd
                    guard.record_turn("gpt-4o-mini", in_tok, actual_out, event_id=f"ev-{idx}")
                    self.assertAlmostEqual(guard.total_cost_usd, before, places=8)
                else:
                    guard.release_reservation(res.reservation_id, note="prop_release")

            self.assertAlmostEqual(guard.reserved_cost_usd, 0.0, places=8)
            self.assertEqual(guard.reserved_tokens, 0)
            self.assertLessEqual(guard.total_cost_usd, cap + 1e-6)
            snap = pool.status()
            self.assertAlmostEqual(snap["reserved_usd"], 0.0, places=8)
            self.assertAlmostEqual(snap["spent_usd"], guard.total_cost_usd, places=5)

        @given(text=st.text(min_size=0, max_size=400))
        @settings(max_examples=100, deadline=None)
        def test_normalize_and_redact_total_functions_and_idempotent(self, text: str) -> None:
            norm, signals = normalize_untrusted_text(text)
            self.assertIsInstance(norm, str)
            self.assertIsInstance(signals, list)

            red1, hits1 = redact_sensitive_data(text, redact_pii=True)
            red2, hits2 = redact_sensitive_data(red1, redact_pii=True)
            self.assertEqual(red1, red2)
            self.assertEqual(hits2, [])
            self.assertIsInstance(hits1, list)

        @given(
            tool=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_.-", min_size=1, max_size=24),
            agent=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=12),
        )
        @settings(max_examples=80, deadline=None)
        def test_authorize_tool_deny_precedes_later_allow(self, tool: str, agent: str) -> None:
            rules = (
                PolicyRule(name="explicit-deny", effect="deny", agent_pattern=agent, tool_pattern=tool),
                PolicyRule(name="wildcard-allow", effect="allow", agent_pattern="*", tool_pattern="*"),
            )
            denial_reason = authorize_tool_call(tool, agent_id=agent, policy_rules=rules)
            self.assertIsNotNone(denial_reason)

else:

    @unittest.skip("optional dev dependency 'hypothesis' not installed")
    class TestPropertyInvariants(unittest.TestCase):  # type: ignore[no-redef]
        def test_hypothesis_skipped_in_stdlib_only_env(self) -> None:
            pass


if __name__ == "__main__":
    unittest.main()
