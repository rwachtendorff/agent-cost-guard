"""TDD regression and hardening tests for NES Level 4 compliance (Olas 1 & 2)."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agent_cost_guard  # noqa: E402
from agent_cost_guard import (  # noqa: E402
    GuardConfig,
    GuardError,
    MCPStdioProxy,
    SessionGuard,
    SharedBudgetPool,
)
from agent_cost_guard.claude_hooks import _load_session_state  # noqa: E402
from scripts import build_mcpb, collect_metrics, generate_sbom  # noqa: E402


class TestOla1Hardening(unittest.TestCase):
    def test_public_all_exports_all_imported_symbols(self) -> None:
        expected = {
            "CostSource",
            "LedgerEntry",
            "AgentLifecycleHook",
            "guarded_llm_call",
            "PRICING_CATALOG_SOURCES",
            "PRICING_CATALOG_VERSION",
            "get_pricing_catalog_metadata",
        }
        self.assertTrue(expected.issubset(set(agent_cost_guard.__all__)))

    def test_shared_budget_pool_connect_without_db_raises_runtime_error(self) -> None:
        pool = SharedBudgetPool(max_cost_usd=10.0, db_path=None)
        with self.assertRaises(RuntimeError):
            pool._connect()

    def test_load_or_create_warns_or_fails_on_corrupted_state(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_path = Path(td) / "corrupt_state.json"
            state_path.write_text("{not-valid-json", encoding="utf-8")

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                guard = SessionGuard.load_or_create(
                    "s-corrupt",
                    GuardConfig(state_path=str(state_path)),
                )
            self.assertEqual(guard.step_count, 0)
            self.assertTrue(
                any(issubclass(w.category, RuntimeWarning) for w in caught),
                "Corrupted state recovery must emit a RuntimeWarning rather than silently failing open",
            )

            with self.assertRaises(GuardError):
                SessionGuard.load_or_create(
                    "s-corrupt",
                    GuardConfig(state_path=str(state_path)),
                    fail_on_corrupted_state=True,
                )

            # Non-dict JSON ([], null) and malformed nested schema must also warn/fail closed
            for bad_payload in ("[]", "null", '{"session_id": "s-corrupt", "spend_by_model": "not-a-dict"}'):
                state_path.write_text(bad_payload, encoding="utf-8")
                with warnings.catch_warnings(record=True) as w_bad:
                    warnings.simplefilter("always")
                    g_bad = SessionGuard.load_or_create("s-corrupt", GuardConfig(state_path=str(state_path)))
                self.assertEqual(g_bad.step_count, 0)
                self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in w_bad), bad_payload)
                with self.assertRaises(GuardError):
                    SessionGuard.load_or_create(
                        "s-corrupt",
                        GuardConfig(state_path=str(state_path)),
                        fail_on_corrupted_state=True,
                    )

    def test_claude_hooks_corrupted_state_emits_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_file = Path(td) / "hook_corrupt.json"
            for bad_payload in ("{corrupt", "[]", "null"):
                state_file.write_text(bad_payload, encoding="utf-8")
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    st = _load_session_state(state_file)
                self.assertEqual(st["step_count"], 0)
                self.assertTrue(
                    any(issubclass(w.category, RuntimeWarning) for w in caught),
                    f"Corrupted Claude hook state ({bad_payload}) must emit a RuntimeWarning",
                )

    def test_mcp_proxy_deterministic_clock_ttl_eviction(self) -> None:
        now = [1000.0]

        def fake_clock() -> float:
            return now[0]

        guard = SessionGuard("s-clock", GuardConfig(max_steps=10, max_cost_usd=10.0))
        proxy = MCPStdioProxy(
            guard=guard,
            model="gpt-4o-mini",
            pending_ttl_s=5.0,
            max_pending_calls=2,
            clock=fake_clock,
        )

        req_a = json.dumps(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "fetch", "arguments": {"q": "a"}}}
        )
        fwd_a, err_a = proxy.handle_client_line(req_a)
        self.assertIsNotNone(fwd_a)
        self.assertIsNone(err_a)

        # Advance virtual clock past TTL deterministically (no sleep!)
        now[0] += 6.0

        req_b = json.dumps(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "fetch", "arguments": {"q": "b"}}}
        )
        req_c = json.dumps(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "fetch", "arguments": {"q": "c"}}}
        )
        self.assertIsNotNone(proxy.handle_client_line(req_b)[0])
        self.assertIsNotNone(proxy.handle_client_line(req_c)[0])

        # id=1 is now expired; a 4th in-flight request overflows max_pending_calls=2
        req_d = json.dumps(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "fetch", "arguments": {"q": "d"}}}
        )
        fwd_d, err_d = proxy.handle_client_line(req_d)
        self.assertIsNone(fwd_d)
        self.assertIsNotNone(err_d)
        self.assertEqual(json.loads(err_d or "{}")["error"]["data"]["guard"], "pending_overflow")

    def test_collect_metrics_rejects_non_https_schemes(self) -> None:
        for bad in (
            "file:///etc/passwd",
            "http://example.com",
            "https://",
            "https:///only-path",
            "https://example.com\r\nX-Injected: 1",
        ):
            with self.assertRaises(ValueError):
                collect_metrics.http_json(bad)
            with self.assertRaises(ValueError):
                collect_metrics.http_text(bad)

        # Redirect handler must reject downgrade redirects to http:// or empty netloc
        handler = collect_metrics._HTTPSOnlyRedirectHandler()
        import urllib.request

        req = urllib.request.Request("https://api.github.com/repos/x/y")
        with self.assertRaises(ValueError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://downgrade.example/x")

    def test_sbom_and_mcpb_builds_are_lf_reproducible_on_windows(self) -> None:
        bom = generate_sbom.build_sbom()
        self.assertGreaterEqual(len(bom["components"]), 15)
        # Every component hash must match LF-normalized file content regardless of CRLF on disk
        for comp in bom["components"]:
            raw_lf = (ROOT / comp["name"]).read_bytes().replace(b"\r\n", b"\n")
            expected = hashlib.sha256(raw_lf).hexdigest()
            self.assertEqual(comp["hashes"][0]["content"], expected, f"Non-LF hash for {comp['name']}")

        with tempfile.TemporaryDirectory() as td:
            out_a = Path(td) / "a.mcpb"
            out_b = Path(td) / "b.mcpb"
            _, sha_a = build_mcpb.build_mcpb(out_a)
            _, sha_b = build_mcpb.build_mcpb(out_b)
            self.assertEqual(sha_a, sha_b)
            # Verify no CRLF bytes leaked into packaged Python/JSON members
            import zipfile

            with zipfile.ZipFile(out_a, "r") as zf:
                for name in zf.namelist():
                    if name.endswith((".py", ".json")):
                        self.assertNotIn(b"\r\n", zf.read(name), f"CRLF leaked into {name}")


if __name__ == "__main__":
    unittest.main()
