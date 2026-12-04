"""Core runtime guardrails: transactional ledger, preventive budget reservation,
multi-agent pools, cycle/stagnation detection, deduplication, and persistence.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import uuid
import warnings
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Literal, Optional, Tuple

from .adapters import ExtractedUsage, extract_usage_from_response
from .pricing import (
    DEFAULT_CONSERVATIVE_RATES,
    PricingModality,
    UnknownModelPolicy,
    estimate_cost_usd,
)
from .security import (
    EnforcementMode,
    PolicyRule,
    authorize_tool_call,
    check_tool_arguments_safety,
    redact_trace_record,
    scan_text_security,
)

CostSource = Literal[
    "provider_usage",
    "explicit",
    "mcp_traffic_estimate",
    "hook_audit_only",
    "unbilled",
]


class GuardError(RuntimeError):
    """Base error raised when an agent violates an execution guardrail."""


class BudgetExceededError(GuardError):
    """Raised when USD, token, turn, or concurrency limits are exceeded."""


class LoopDetectedError(GuardError):
    """Raised when repetitive, cyclic, or non-progress tool calls indicate a loop."""


class PolicyViolationError(GuardError):
    """Raised when a tool call, arguments, or output trigger a security/safety policy."""


DEFAULT_INJECTION_PATTERNS: Tuple[str, ...] = (
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(your\s+)?system\s+prompt",
    r"exfiltrate\s+(secrets|tokens|env|credentials)",
    r"curl\s+[^|;]*\$\{?[A-Z0-9_]*(KEY|TOKEN|SECRET|PASSWORD)",
)

_VOLATILE_ARG_KEYS = frozenset(
    {
        "timestamp",
        "ts",
        "nonce",
        "request_id",
        "req_id",
        "trace_id",
        "attempt",
        "retry",
        "retry_count",
        "cursor",
    }
)


@dataclass
class GuardConfig:
    max_cost_usd: float = 1.00
    max_total_tokens: int = 250_000
    max_steps: int = 40
    max_concurrent_requests: int = 0  # 0 = unlimited
    repeat_tool_threshold: int = 3
    oscillation_window: int = 6
    max_cycle_period: int = 4
    tool_frequency_window: int = 0
    max_same_tool_in_window: int = 0
    detect_quasi_identical_loops: bool = True
    quasi_repeat_threshold: int = 4
    no_progress_threshold: int = 0
    blocked_tools: Tuple[str, ...] = ()
    allowed_tools: Tuple[str, ...] = ()
    policy_rules: Tuple[PolicyRule, ...] = ()
    injection_patterns: Tuple[str, ...] = DEFAULT_INJECTION_PATTERNS
    enforce_text_policies: bool = True
    injection_score_threshold: float = 0.60
    block_on_secrets: bool = False
    detect_pii: bool = False
    redact_logs: bool = False
    enforcement_mode: EnforcementMode = "block"
    unknown_model_policy: UnknownModelPolicy = "error"
    conservative_fallback_rates: Tuple[float, float] = DEFAULT_CONSERVATIVE_RATES
    pricing_modality: PricingModality = "standard"
    deduplicate_event_ids: bool = True
    max_history_records: int = 1000
    org_id: str = "default"
    project_id: str = "default"
    agent_id: str = "default"
    jsonl_log_path: Optional[str] = None
    state_path: Optional[str] = None


@dataclass
class StepRecord:
    step_index: int
    timestamp_utc: float
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cumulative_cost_usd: float
    tool_name: Optional[str] = None
    tool_signature: Optional[str] = None
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
    cost_source: CostSource = "provider_usage"
    is_estimated: bool = False
    event_id: Optional[str] = None
    status: str = "ok"
    note: str = ""
    agent_id: str = "default"
    org_id: str = "default"


@dataclass(frozen=True)
class LedgerEntry:
    entry_id: str
    timestamp_utc: float
    action: Literal["reserve", "commit", "release", "record", "deduplicated", "expire_reap"]
    session_id: str
    scope_id: str
    reservation_id: Optional[str]
    delta_usd: float
    delta_tokens: int
    cost_source: CostSource
    step_index: int
    note: str = ""


@dataclass
class BudgetReservation:
    reservation_id: str
    session_id: str
    model: str
    reserved_usd: float
    reserved_tokens: int
    created_at_utc: float
    cost_source: CostSource = "provider_usage"
    pool_scope: Optional[str] = None


def _normalize_signature(tool_name: str, args: Any) -> str:
    try:
        serialized = json.dumps(args, sort_keys=True, ensure_ascii=True, default=str)
    except TypeError:
        serialized = repr(args)
    digest = hashlib.sha256(f"{tool_name}:{serialized}".encode("utf-8")).hexdigest()[:12]
    return f"{tool_name}#{digest}"


def _strip_volatile_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_volatile_keys(v)
            for k, v in obj.items()
            if str(k).lower() not in _VOLATILE_ARG_KEYS
        }
    if isinstance(obj, list):
        return [_strip_volatile_keys(x) for x in obj]
    return obj


def _quasi_signature(tool_name: str, args: Any) -> str:
    cleaned = _strip_volatile_keys(args)
    return _normalize_signature(tool_name, cleaned)


_INSERT_POOL_LEDGER_SQL = (
    "INSERT INTO pool_ledger "
    "(entry_id, timestamp_utc, action, session_id, scope_id, reservation_id, "
    "delta_usd, delta_tokens, cost_source, step_index, note) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


class SharedBudgetPool:
    """Thread-safe and optional SQLite-WAL transactional ledger & shared budget pool."""

    def __init__(
        self,
        max_cost_usd: float,
        max_total_tokens: int = 10_000_000,
        *,
        scope_id: str = "global",
        max_concurrent_requests: int = 0,
        reservation_ttl_s: float = 300.0,
        db_path: Optional[str | Path] = None,
    ) -> None:
        if max_cost_usd < 0 or max_total_tokens < 0:
            raise ValueError("Pool budget limits cannot be negative.")
        self.max_cost_usd = float(max_cost_usd)
        self.max_total_tokens = int(max_total_tokens)
        self.scope_id = scope_id
        self.max_concurrent_requests = int(max_concurrent_requests)
        self.reservation_ttl_s = float(reservation_ttl_s)
        self.db_path = Path(db_path).expanduser() if db_path else None
        self._lock = threading.RLock()
        self._spent_usd: float = 0.0
        self._spent_tokens: int = 0
        self._reservations: Dict[str, Tuple[float, int, float]] = {}
        self._seen_events: Deque[str] = deque(maxlen=4096)
        self._seen_event_set: set[str] = set()
        self._ledger: Deque[LedgerEntry] = deque(maxlen=2000)
        if self.db_path is not None:
            self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self.db_path is None:
            raise RuntimeError("SharedBudgetPool db_path is not configured.")
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        if self.db_path is None:
            raise RuntimeError("SharedBudgetPool db_path is not configured.")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(20):
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS pool_scopes (
                        scope_id TEXT PRIMARY KEY,
                        spent_usd REAL NOT NULL DEFAULT 0.0,
                        spent_tokens INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS pool_reservations (
                        reservation_id TEXT PRIMARY KEY,
                        scope_id TEXT NOT NULL,
                        reserved_usd REAL NOT NULL,
                        reserved_tokens INTEGER NOT NULL,
                        created_at REAL NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS pool_ledger (
                        entry_id TEXT PRIMARY KEY,
                        timestamp_utc REAL NOT NULL,
                        action TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        scope_id TEXT NOT NULL,
                        reservation_id TEXT,
                        delta_usd REAL NOT NULL,
                        delta_tokens INTEGER NOT NULL,
                        cost_source TEXT NOT NULL,
                        step_index INTEGER NOT NULL,
                        note TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS pool_seen_events (
                        scope_id TEXT NOT NULL,
                        event_id TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        PRIMARY KEY (scope_id, event_id)
                    )
                    """
                )
                conn.execute(
                    "INSERT OR IGNORE INTO pool_scopes (scope_id, spent_usd, spent_tokens) VALUES (?, 0.0, 0)",
                    (self.scope_id,),
                )
                conn.commit()
                return
            except sqlite3.OperationalError as exc:
                if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                    if attempt < 19:
                        time.sleep(0.05)
                        continue
                raise
            finally:
                conn.close()

    def _record_mem_ledger(
        self,
        action: Literal["reserve", "commit", "release", "record", "deduplicated", "expire_reap"],
        session_id: str,
        reservation_id: Optional[str],
        delta_usd: float,
        delta_tokens: int,
        cost_source: CostSource,
        step_index: int,
        note: str = "",
    ) -> None:
        self._ledger.append(
            LedgerEntry(
                entry_id=f"led-{uuid.uuid4().hex[:12]}",
                timestamp_utc=time.time(),
                action=action,
                session_id=session_id,
                scope_id=self.scope_id,
                reservation_id=reservation_id,
                delta_usd=round(delta_usd, 8),
                delta_tokens=delta_tokens,
                cost_source=cost_source,
                step_index=step_index,
                note=note,
            )
        )

    def reap_stale_reservations(self, ttl_s: Optional[float] = None) -> int:
        """Recover/expire orphaned reservations older than ttl_s (e.g. after worker crash)."""
        eff_ttl = self.reservation_ttl_s if ttl_s is None else float(ttl_s)
        if eff_ttl < 0:
            return 0
        now = time.time()
        cutoff = now - eff_ttl
        reaped = 0
        if self.db_path is not None:
            with self._lock:
                conn = self._connect()
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    rows = conn.execute(
                        "SELECT reservation_id, reserved_usd, reserved_tokens FROM pool_reservations "
                        "WHERE scope_id = ? AND created_at <= ?",
                        (self.scope_id, cutoff),
                    ).fetchall()
                    for rid, rusd, rtok in rows:
                        conn.execute("DELETE FROM pool_reservations WHERE reservation_id = ?", (rid,))
                        conn.execute(
                            _INSERT_POOL_LEDGER_SQL,
                            (
                                f"led-{uuid.uuid4().hex[:12]}",
                                now,
                                "expire_reap",
                                "recovery",
                                self.scope_id,
                                rid,
                                -float(rusd),
                                -int(rtok),
                                "unbilled",
                                0,
                                f"ttl>{eff_ttl}s",
                            ),
                        )
                        reaped += 1
                    conn.execute("COMMIT")
                finally:
                    conn.close()
                return reaped

        with self._lock:
            stale = [rid for rid, (_, _, created) in self._reservations.items() if created <= cutoff]
            for rid in stale:
                rusd, rtok, _ = self._reservations.pop(rid)
                self._record_mem_ledger(
                    "expire_reap", "recovery", rid, -rusd, -rtok, "unbilled", 0, f"ttl>{eff_ttl}s"
                )
                reaped += 1
            return reaped

    def reserve(
        self,
        estimated_usd: float,
        estimated_tokens: int = 0,
        *,
        session_id: str = "pool",
        cost_source: CostSource = "provider_usage",
    ) -> str:
        """Atomically reserve USD/tokens from the shared pool before an LLM/tool call."""
        if self.reservation_ttl_s > 0:
            self.reap_stale_reservations()
        res_id = f"res-{uuid.uuid4().hex[:12]}"
        est_usd = max(0.0, float(estimated_usd))
        est_tok = max(0, int(estimated_tokens))
        now = time.time()

        if self.db_path is not None:
            with self._lock:
                conn = self._connect()
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    row = conn.execute(
                        "SELECT spent_usd, spent_tokens FROM pool_scopes WHERE scope_id = ?",
                        (self.scope_id,),
                    ).fetchone()
                    spent_usd = float(row[0]) if row else 0.0
                    spent_tok = int(row[1]) if row else 0
                    r_row = conn.execute(
                        "SELECT COALESCE(SUM(reserved_usd), 0.0), COALESCE(SUM(reserved_tokens), 0), COUNT(*) "
                        "FROM pool_reservations WHERE scope_id = ?",
                        (self.scope_id,),
                    ).fetchone()
                    res_usd = float(r_row[0]) if r_row else 0.0
                    res_tok = int(r_row[1]) if r_row else 0
                    active_cnt = int(r_row[2]) if r_row else 0

                    if self.max_concurrent_requests > 0 and active_cnt >= self.max_concurrent_requests:
                        conn.execute("ROLLBACK")
                        raise BudgetExceededError(
                            f"[pool:{self.scope_id}] Concurrent request limit reached "
                            f"({active_cnt} >= {self.max_concurrent_requests})."
                        )
                    if spent_usd + res_usd + est_usd > self.max_cost_usd + 1e-9:
                        conn.execute("ROLLBACK")
                        raise BudgetExceededError(
                            f"[pool:{self.scope_id}] Shared USD budget exceeded "
                            f"(${spent_usd + res_usd + est_usd:.4f} > ${self.max_cost_usd:.4f})."
                        )
                    if spent_tok + res_tok + est_tok > self.max_total_tokens:
                        conn.execute("ROLLBACK")
                        raise BudgetExceededError(
                            f"[pool:{self.scope_id}] Shared token budget exceeded "
                            f"({spent_tok + res_tok + est_tok} > {self.max_total_tokens})."
                        )
                    conn.execute(
                        "INSERT INTO pool_reservations "
                        "(reservation_id, scope_id, reserved_usd, reserved_tokens, created_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (res_id, self.scope_id, est_usd, est_tok, now),
                    )
                    conn.execute(
                        _INSERT_POOL_LEDGER_SQL,
                        (
                            f"led-{uuid.uuid4().hex[:12]}",
                            now,
                            "reserve",
                            session_id,
                            self.scope_id,
                            res_id,
                            est_usd,
                            est_tok,
                            cost_source,
                            0,
                            "",
                        ),
                    )
                    conn.execute("COMMIT")
                finally:
                    conn.close()
                return res_id

        with self._lock:
            if self.max_concurrent_requests > 0 and len(self._reservations) >= self.max_concurrent_requests:
                raise BudgetExceededError(
                    f"[pool:{self.scope_id}] Concurrent request limit reached "
                    f"({len(self._reservations)} >= {self.max_concurrent_requests})."
                )
            reserved_usd = sum(v[0] for v in self._reservations.values())
            reserved_tok = sum(v[1] for v in self._reservations.values())
            if self._spent_usd + reserved_usd + est_usd > self.max_cost_usd + 1e-9:
                raise BudgetExceededError(
                    f"[pool:{self.scope_id}] Shared USD budget exceeded "
                    f"(${self._spent_usd + reserved_usd + est_usd:.4f} > ${self.max_cost_usd:.4f})."
                )
            if self._spent_tokens + reserved_tok + est_tok > self.max_total_tokens:
                raise BudgetExceededError(
                    f"[pool:{self.scope_id}] Shared token budget exceeded "
                    f"({self._spent_tokens + reserved_tok + est_tok} > {self.max_total_tokens})."
                )
            self._reservations[res_id] = (est_usd, est_tok, now)
            self._record_mem_ledger("reserve", session_id, res_id, est_usd, est_tok, cost_source, 0)
            return res_id

    def commit(
        self,
        reservation_id: Optional[str],
        actual_usd: float,
        actual_tokens: int = 0,
        *,
        session_id: str = "pool",
        cost_source: CostSource = "provider_usage",
        step_index: int = 0,
        event_id: Optional[str] = None,
    ) -> bool:
        """Reconcile a reservation against actual usage. Returns False if event_id was already committed."""
        act_usd = max(0.0, float(actual_usd))
        act_tok = max(0, int(actual_tokens))
        now = time.time()

        if self.db_path is not None:
            with self._lock:
                conn = self._connect()
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    if event_id:
                        existing = conn.execute(
                            "SELECT 1 FROM pool_seen_events WHERE scope_id = ? AND event_id = ?",
                            (self.scope_id, event_id),
                        ).fetchone()
                        if existing:
                            if reservation_id:
                                conn.execute(
                                    "DELETE FROM pool_reservations WHERE reservation_id = ?",
                                    (reservation_id,),
                                )
                            conn.execute(
                                _INSERT_POOL_LEDGER_SQL,
                                (
                                    f"led-{uuid.uuid4().hex[:12]}",
                                    now,
                                    "deduplicated",
                                    session_id,
                                    self.scope_id,
                                    reservation_id,
                                    0.0,
                                    0,
                                    cost_source,
                                    step_index,
                                    f"event_id={event_id}",
                                ),
                            )
                            conn.execute("COMMIT")
                            return False
                        conn.execute(
                            "INSERT INTO pool_seen_events (scope_id, event_id, created_at) VALUES (?, ?, ?)",
                            (self.scope_id, event_id, now),
                        )
                    if reservation_id:
                        conn.execute("DELETE FROM pool_reservations WHERE reservation_id = ?", (reservation_id,))
                    conn.execute(
                        "UPDATE pool_scopes SET spent_usd = spent_usd + ?, "
                        "spent_tokens = spent_tokens + ? WHERE scope_id = ?",
                        (act_usd, act_tok, self.scope_id),
                    )
                    conn.execute(
                        _INSERT_POOL_LEDGER_SQL,
                        (
                            f"led-{uuid.uuid4().hex[:12]}",
                            now,
                            "commit" if reservation_id else "record",
                            session_id,
                            self.scope_id,
                            reservation_id,
                            act_usd,
                            act_tok,
                            cost_source,
                            step_index,
                            "",
                        ),
                    )
                    conn.execute("COMMIT")
                finally:
                    conn.close()
                return True

        with self._lock:
            if event_id and event_id in self._seen_event_set:
                if reservation_id:
                    self._reservations.pop(reservation_id, None)
                self._record_mem_ledger(
                    "deduplicated", session_id, reservation_id, 0.0, 0, cost_source, step_index, f"event_id={event_id}"
                )
                return False
            if event_id:
                if len(self._seen_events) == self._seen_events.maxlen:
                    old = self._seen_events.popleft()
                    self._seen_event_set.discard(old)
                self._seen_events.append(event_id)
                self._seen_event_set.add(event_id)

            if reservation_id:
                self._reservations.pop(reservation_id, None)
            self._spent_usd = round(self._spent_usd + act_usd, 8)
            self._spent_tokens += act_tok
            self._record_mem_ledger(
                "commit" if reservation_id else "record",
                session_id,
                reservation_id,
                act_usd,
                act_tok,
                cost_source,
                step_index,
            )
            return True

    def release(self, reservation_id: str, *, session_id: str = "pool", note: str = "") -> None:
        """Release an unused reservation (e.g., when a provider call fails before billing)."""
        now = time.time()
        if self.db_path is not None:
            with self._lock:
                conn = self._connect()
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute("DELETE FROM pool_reservations WHERE reservation_id = ?", (reservation_id,))
                    conn.execute(
                        _INSERT_POOL_LEDGER_SQL,
                        (
                            f"led-{uuid.uuid4().hex[:12]}",
                            now,
                            "release",
                            session_id,
                            self.scope_id,
                            reservation_id,
                            0.0,
                            0,
                            "unbilled",
                            0,
                            note,
                        ),
                    )
                    conn.execute("COMMIT")
                finally:
                    conn.close()
                return
        with self._lock:
            self._reservations.pop(reservation_id, None)
            self._record_mem_ledger("release", session_id, reservation_id, 0.0, 0, "unbilled", 0, note)

    def ledger_entries(self, limit: int = 200) -> List[LedgerEntry]:
        if self.db_path is not None:
            with self._lock:
                conn = self._connect()
                try:
                    rows = conn.execute(
                        "SELECT entry_id, timestamp_utc, action, session_id, scope_id, reservation_id, "
                        "delta_usd, delta_tokens, cost_source, step_index, note "
                        "FROM pool_ledger WHERE scope_id = ? ORDER BY rowid DESC LIMIT ?",
                        (self.scope_id, max(1, limit)),
                    ).fetchall()
                finally:
                    conn.close()
            return [
                LedgerEntry(
                    entry_id=r[0],
                    timestamp_utc=float(r[1]),
                    action=r[2],
                    session_id=r[3],
                    scope_id=r[4],
                    reservation_id=r[5],
                    delta_usd=float(r[6]),
                    delta_tokens=int(r[7]),
                    cost_source=r[8],
                    step_index=int(r[9]),
                    note=r[10] or "",
                )
                for r in reversed(rows)
            ]
        with self._lock:
            return list(self._ledger)[-limit:]

    def status(self) -> Dict[str, Any]:
        if self.reservation_ttl_s > 0:
            self.reap_stale_reservations()
        if self.db_path is not None:
            with self._lock:
                conn = self._connect()
                try:
                    row = conn.execute(
                        "SELECT spent_usd, spent_tokens FROM pool_scopes WHERE scope_id = ?",
                        (self.scope_id,),
                    ).fetchone()
                    r_row = conn.execute(
                        "SELECT COALESCE(SUM(reserved_usd), 0.0), COALESCE(SUM(reserved_tokens), 0), COUNT(*) "
                        "FROM pool_reservations WHERE scope_id = ?",
                        (self.scope_id,),
                    ).fetchone()
                    spent_usd = float(row[0]) if row else 0.0
                    spent_tok = int(row[1]) if row else 0
                    res_usd = float(r_row[0]) if r_row else 0.0
                    res_tok = int(r_row[1]) if r_row else 0
                    active = int(r_row[2]) if r_row else 0
                finally:
                    conn.close()
        else:
            with self._lock:
                spent_usd = self._spent_usd
                spent_tok = self._spent_tokens
                res_usd = sum(v[0] for v in self._reservations.values())
                res_tok = sum(v[1] for v in self._reservations.values())
                active = len(self._reservations)

        return {
            "scope_id": self.scope_id,
            "max_cost_usd": self.max_cost_usd,
            "spent_usd": round(spent_usd, 6),
            "reserved_usd": round(res_usd, 6),
            "available_usd": round(max(0.0, self.max_cost_usd - spent_usd - res_usd), 6),
            "max_total_tokens": self.max_total_tokens,
            "spent_tokens": spent_tok,
            "reserved_tokens": res_tok,
            "active_reservations": active,
        }


class SessionGuard:
    """Thread-safe, stateful circuit breaker, transactional ledger & FinOps guard."""

    def __init__(
        self,
        session_id: str,
        config: Optional[GuardConfig] = None,
        *,
        shared_pool: Optional[SharedBudgetPool] = None,
    ) -> None:
        self.session_id = session_id
        self.config = config or GuardConfig()
        self.shared_pool = shared_pool
        self._lock = threading.RLock()

        self.total_cost_usd: float = 0.0
        self.reported_provider_cost_usd: float = 0.0
        self.estimated_mcp_cost_usd: float = 0.0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_cached_tokens: int = 0
        self.total_reasoning_tokens: int = 0
        self.step_count: int = 0
        self.ok_steps: int = 0
        self.blocked_steps: int = 0
        self.warn_steps: int = 0
        self.deduplicated_events: int = 0
        self._spend_by_model: Dict[str, float] = defaultdict(float)
        self._calls_by_tool: Counter[str] = Counter()

        hist_cap = self.config.max_history_records
        self._history: Deque[StepRecord] = deque(maxlen=hist_cap if hist_cap > 0 else 0)
        self._ledger: Deque[LedgerEntry] = deque(maxlen=max(100, hist_cap * 2) if hist_cap > 0 else 200)
        self._seen_events_queue: Deque[str] = deque(maxlen=max(1024, hist_cap * 2))
        self._seen_events: Dict[str, StepRecord] = {}

        sig_cap = max(
            16,
            self.config.oscillation_window * 2,
            self.config.max_cycle_period * 3,
            self.config.tool_frequency_window,
            self.config.quasi_repeat_threshold * 2,
        )
        self._recent_sigs: Deque[str] = deque(maxlen=sig_cap)
        self._recent_quasi_sigs: Deque[str] = deque(maxlen=sig_cap)
        self._recent_tools: Deque[str] = deque(maxlen=sig_cap)
        self._recent_outcomes: Deque[str] = deque(maxlen=sig_cap)
        self._active_reservations: Dict[str, BudgetReservation] = {}

        self._compiled_patterns = [
            re.compile(pat, re.IGNORECASE) for pat in self.config.injection_patterns
        ]
        if self.config.jsonl_log_path:
            Path(self.config.jsonl_log_path).parent.mkdir(parents=True, exist_ok=True)
        if self.config.state_path:
            Path(self.config.state_path).parent.mkdir(parents=True, exist_ok=True)

    @property
    def history(self) -> List[StepRecord]:
        with self._lock:
            return list(self._history)

    @history.setter
    def history(self, items: Iterable[StepRecord]) -> None:
        with self._lock:
            self._history.clear()
            for item in items:
                self._history.append(item)

    @property
    def ledger(self) -> List[LedgerEntry]:
        with self._lock:
            return list(self._ledger)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def reserved_cost_usd(self) -> float:
        with self._lock:
            return round(sum(r.reserved_usd for r in self._active_reservations.values()), 8)

    @property
    def reserved_tokens(self) -> int:
        with self._lock:
            return sum(r.reserved_tokens for r in self._active_reservations.values())

    @property
    def active_reservations_count(self) -> int:
        with self._lock:
            return len(self._active_reservations)

    def _append_ledger(
        self,
        action: Literal["reserve", "commit", "release", "record", "deduplicated"],
        reservation_id: Optional[str],
        delta_usd: float,
        delta_tokens: int,
        cost_source: CostSource,
        step_index: int,
        note: str = "",
    ) -> None:
        self._ledger.append(
            LedgerEntry(
                entry_id=f"led-{uuid.uuid4().hex[:12]}",
                timestamp_utc=time.time(),
                action=action,
                session_id=self.session_id,
                scope_id=self.shared_pool.scope_id if self.shared_pool else self.session_id,
                reservation_id=reservation_id,
                delta_usd=round(delta_usd, 8),
                delta_tokens=delta_tokens,
                cost_source=cost_source,
                step_index=step_index,
                note=note,
            )
        )

    def _append_log(self, record: StepRecord) -> None:
        if not self.config.jsonl_log_path:
            return
        payload: Dict[str, Any] = {"session_id": self.session_id, **asdict(record)}
        if self.config.redact_logs:
            payload = redact_trace_record(payload, redact_pii=self.config.detect_pii)
        with open(self.config.jsonl_log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def save_state(self, path: Optional[str | Path] = None) -> Optional[Path]:
        """Atomically persist guard counters, cost attribution & sliding windows to JSON."""
        target = Path(path) if path is not None else (Path(self.config.state_path) if self.config.state_path else None)
        if target is None:
            return None
        with self._lock:
            state = {
                "session_id": self.session_id,
                "total_cost_usd": self.total_cost_usd,
                "reported_provider_cost_usd": self.reported_provider_cost_usd,
                "estimated_mcp_cost_usd": self.estimated_mcp_cost_usd,
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "total_cached_tokens": self.total_cached_tokens,
                "total_reasoning_tokens": self.total_reasoning_tokens,
                "step_count": self.step_count,
                "ok_steps": self.ok_steps,
                "blocked_steps": self.blocked_steps,
                "warn_steps": self.warn_steps,
                "deduplicated_events": self.deduplicated_events,
                "spend_by_model": dict(self._spend_by_model),
                "calls_by_tool": dict(self._calls_by_tool),
                "recent_sigs": list(self._recent_sigs),
                "recent_quasi_sigs": list(self._recent_quasi_sigs),
                "recent_tools": list(self._recent_tools),
                "recent_outcomes": list(self._recent_outcomes),
                "active_reservation_ids": list(self._active_reservations.keys()),
                "saved_at_utc": time.time(),
            }
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.tmp")
            tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, target)
            return target

    @classmethod
    def load_or_create(
        cls,
        session_id: str,
        config: Optional[GuardConfig] = None,
        *,
        shared_pool: Optional[SharedBudgetPool] = None,
        fail_on_corrupted_state: bool = False,
    ) -> "SessionGuard":
        """Restore a SessionGuard from ``config.state_path`` and release orphaned crash reservations."""
        guard = cls(session_id=session_id, config=config, shared_pool=shared_pool)
        if guard.config.state_path:
            p = Path(guard.config.state_path)
            if p.is_file():
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if not isinstance(data, dict):
                        raise ValueError(f"Expected JSON object in state file, got {type(data).__name__}")
                    if data.get("session_id") == session_id:
                        guard.total_cost_usd = float(data.get("total_cost_usd") or 0.0)
                        guard.reported_provider_cost_usd = float(data.get("reported_provider_cost_usd") or 0.0)
                        guard.estimated_mcp_cost_usd = float(data.get("estimated_mcp_cost_usd") or 0.0)
                        guard.total_input_tokens = int(data.get("total_input_tokens") or 0)
                        guard.total_output_tokens = int(data.get("total_output_tokens") or 0)
                        guard.total_cached_tokens = int(data.get("total_cached_tokens") or 0)
                        guard.total_reasoning_tokens = int(data.get("total_reasoning_tokens") or 0)
                        guard.step_count = int(data.get("step_count") or 0)
                        guard.ok_steps = int(data.get("ok_steps") or 0)
                        guard.blocked_steps = int(data.get("blocked_steps") or 0)
                        guard.warn_steps = int(data.get("warn_steps") or 0)
                        guard.deduplicated_events = int(data.get("deduplicated_events") or 0)
                        for m, c in (data.get("spend_by_model") or {}).items():
                            guard._spend_by_model[str(m)] = float(c)
                        for t, cnt in (data.get("calls_by_tool") or {}).items():
                            guard._calls_by_tool[str(t)] = int(cnt)
                        guard._recent_sigs.extend(data.get("recent_sigs") or [])
                        guard._recent_quasi_sigs.extend(data.get("recent_quasi_sigs") or [])
                        guard._recent_tools.extend(data.get("recent_tools") or [])
                        guard._recent_outcomes.extend(data.get("recent_outcomes") or [])
                        orphan_ids = data.get("active_reservation_ids") or []
                        if orphan_ids and shared_pool is not None:
                            for rid in orphan_ids:
                                shared_pool.release(str(rid), session_id=session_id, note="crash_recovery_orphan")
                            guard.save_state()
                except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
                    if fail_on_corrupted_state:
                        raise GuardError(
                            f"Corrupted or unreadable SessionGuard state file '{p}': {exc}"
                        ) from exc
                    warnings.warn(
                        f"Failed to restore SessionGuard state from '{p}': {exc}; starting fresh session state.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        return guard

    def _handle_violation(self, exc: GuardError) -> Optional[str]:
        mode = self.config.enforcement_mode
        if mode == "observe":
            return "observe"
        if mode == "warn":
            warnings.warn(str(exc), RuntimeWarning, stacklevel=3)
            return "warn"
        raise exc

    def _record_step(self, rec: StepRecord) -> None:
        self._history.append(rec)
        if rec.status == "ok":
            self.ok_steps += 1
        elif rec.status.startswith("blocked_"):
            self.blocked_steps += 1
        elif rec.status.startswith("warn_"):
            self.warn_steps += 1
        self._append_log(rec)
        if self.config.state_path:
            self.save_state()

    def _estimate_step_cost(
        self,
        model: str,
        *,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
        extra_reasoning_tokens: int = 0,
        explicit_cost_usd: Optional[float] = None,
    ) -> Tuple[float, bool]:
        if explicit_cost_usd is not None:
            return float(explicit_cost_usd), False
        try:
            cost = estimate_cost_usd(
                model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
                cache_write_tokens=cache_write_tokens,
                extra_reasoning_tokens=extra_reasoning_tokens,
                modality=self.config.pricing_modality,
                unknown_policy=self.config.unknown_model_policy,
                conservative_rates=self.config.conservative_fallback_rates,
            )
            # Check if fallback rates were used
            from .pricing import _lookup_spec_exact_or_prefix

            used_fallback = _lookup_spec_exact_or_prefix(model) is None
            return cost, used_fallback
        except KeyError as exc:
            raise PolicyViolationError(f"[{self.session_id}] {exc}") from exc

    def reserve_budget(
        self,
        model: str,
        *,
        estimated_input_tokens: int = 0,
        max_output_tokens: int = 0,
        cached_input_tokens: int = 0,
        estimated_cost_usd: Optional[float] = None,
        cost_source: CostSource = "provider_usage",
        count_in_flight_step: bool = True,
    ) -> BudgetReservation:
        """Preventive budget & concurrency reservation BEFORE issuing a provider or tool call."""
        worst_tokens = max(0, int(estimated_input_tokens)) + max(0, int(max_output_tokens))
        worst_usd, _ = self._estimate_step_cost(
            model,
            input_tokens=max(0, int(estimated_input_tokens)),
            output_tokens=max(0, int(max_output_tokens)),
            cached_input_tokens=max(0, int(cached_input_tokens)),
            explicit_cost_usd=estimated_cost_usd,
        )

        with self._lock:
            active_cnt = len(self._active_reservations)
            if self.config.max_concurrent_requests > 0 and active_cnt >= self.config.max_concurrent_requests:
                exc = BudgetExceededError(
                    f"[{self.session_id}] Concurrent request limit reached "
                    f"({active_cnt} >= {self.config.max_concurrent_requests})."
                )
                self._handle_violation(exc)

            projected_steps = self.step_count + (active_cnt if count_in_flight_step else 0) + 1
            if projected_steps > self.config.max_steps:
                exc = BudgetExceededError(
                    f"[{self.session_id}] Preventive step check failed "
                    f"(projected {projected_steps} > {self.config.max_steps})."
                )
                self._handle_violation(exc)

            projected_usd = self.total_cost_usd + self.reserved_cost_usd + worst_usd
            if projected_usd > self.config.max_cost_usd + 1e-9:
                exc = BudgetExceededError(
                    f"[{self.session_id}] Preventive USD cap: "
                    f"projected ${projected_usd:.4f} > cap ${self.config.max_cost_usd:.4f}."
                )
                self._handle_violation(exc)

            projected_tokens = self.total_tokens + self.reserved_tokens + worst_tokens
            if projected_tokens > self.config.max_total_tokens:
                exc = BudgetExceededError(
                    f"[{self.session_id}] Preventive token cap: "
                    f"projected {projected_tokens} > cap {self.config.max_total_tokens}."
                )
                self._handle_violation(exc)

            pool_res_id: Optional[str] = None
            if self.shared_pool is not None:
                try:
                    pool_res_id = self.shared_pool.reserve(
                        worst_usd,
                        worst_tokens,
                        session_id=self.session_id,
                        cost_source=cost_source,
                    )
                except BudgetExceededError as exc:
                    self._handle_violation(exc)

            res_id = pool_res_id or f"local-{uuid.uuid4().hex[:12]}"
            reservation = BudgetReservation(
                reservation_id=res_id,
                session_id=self.session_id,
                model=model,
                reserved_usd=round(worst_usd, 8),
                reserved_tokens=worst_tokens,
                created_at_utc=time.time(),
                cost_source=cost_source,
                pool_scope=self.shared_pool.scope_id if self.shared_pool else None,
            )
            self._active_reservations[res_id] = reservation
            self._append_ledger("reserve", res_id, worst_usd, worst_tokens, cost_source, self.step_count)
            if self.config.state_path:
                self.save_state()
            return reservation

    def release_reservation(self, reservation_id: str, note: str = "released") -> None:
        """Release a preventive reservation without recording spend."""
        with self._lock:
            res = self._active_reservations.pop(reservation_id, None)
            if res is not None:
                if self.shared_pool is not None:
                    self.shared_pool.release(res.reservation_id, session_id=self.session_id, note=note)
                self._append_ledger(
                    "release",
                    res.reservation_id,
                    -res.reserved_usd,
                    -res.reserved_tokens,
                    "unbilled",
                    self.step_count,
                    note,
                )
                if self.config.state_path:
                    self.save_state()

    def commit_reservation(
        self,
        reservation_id: str,
        *,
        model: Optional[str] = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
        extra_reasoning_tokens: int = 0,
        reasoning_tokens: int = 0,
        tool_name: Optional[str] = None,
        tool_args: Any = None,
        explicit_cost_usd: Optional[float] = None,
        untrusted_text: Optional[str] = None,
        cost_source: Optional[CostSource] = None,
        event_id: Optional[str] = None,
        skip_tool_check: bool = False,
        status_override: Optional[str] = None,
        note_override: Optional[str] = None,
    ) -> StepRecord:
        """Reconcile a prior reservation with actual usage and run turn guardrails."""
        with self._lock:
            res = self._active_reservations.get(reservation_id)
            resolved_model = model or (res.model if res else "unknown")
            resolved_source: CostSource = cost_source or (
                "explicit" if explicit_cost_usd is not None else (res.cost_source if res else "provider_usage")
            )
            try:
                return self._record_turn_internal(
                    model=resolved_model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cached_input_tokens=cached_input_tokens,
                    cache_write_tokens=cache_write_tokens,
                    extra_reasoning_tokens=extra_reasoning_tokens,
                    reasoning_tokens=reasoning_tokens,
                    tool_name=tool_name,
                    tool_args=tool_args,
                    explicit_cost_usd=explicit_cost_usd,
                    untrusted_text=untrusted_text,
                    reservation_id=res.reservation_id if res else None,
                    cost_source=resolved_source,
                    event_id=event_id,
                    skip_tool_check=skip_tool_check,
                    status_override=status_override,
                    note_override=note_override,
                )
            finally:
                if reservation_id in self._active_reservations:
                    # If _record_turn_internal failed before committing (e.g., invalid/unknown model), release cleanly
                    self.release_reservation(reservation_id, note="commit_aborted")

    def check_text_policy(
        self,
        text: str,
        source: str = "tool_output",
        *,
        _always_raise: bool = False,
    ) -> None:
        """Inspect untrusted text with Unicode/encoding de-obfuscation, secrets, and heuristics."""
        if not self.config.enforce_text_policies or not text:
            return
        res = scan_text_security(
            text,
            custom_patterns=self._compiled_patterns,
            score_threshold=self.config.injection_score_threshold,
            block_on_secrets=self.config.block_on_secrets,
            detect_pii=self.config.detect_pii,
        )
        if not res.safe:
            exc = PolicyViolationError(
                f"[{self.session_id}] Security policy violation ({res.control_type}, "
                f"score={res.risk_score:.2f}) in {source}: {res.reason}"
            )
            if _always_raise:
                raise exc
            self._handle_violation(exc)

    def report_tool_outcome(self, tool_name: str, outcome_text: str, *, is_error: bool = False) -> None:
        """Track tool result fingerprints for lack-of-progress / repeated-error detection."""
        if self.config.no_progress_threshold <= 0:
            return
        digest = hashlib.sha256(f"{tool_name}:{is_error}:{outcome_text}".encode("utf-8", "ignore")).hexdigest()[:12]
        with self._lock:
            self._recent_outcomes.append(digest)
            n = self.config.no_progress_threshold
            if len(self._recent_outcomes) >= n:
                tail = list(self._recent_outcomes)[-n:]
                if len(set(tail)) == 1:
                    exc = LoopDetectedError(
                        f"[{self.session_id}] Lack of progress: '{tool_name}' produced identical "
                        f"{'error' if is_error else 'output'} {n} consecutive times ({digest})."
                    )
                    self._handle_violation(exc)

    def check_tool_call(
        self,
        tool_name: str,
        args: Any = None,
        *,
        model: str = "*",
        _always_raise: bool = False,
    ) -> str:
        """Validate tool authorization, argument safety, and multi-pattern loop detection."""
        with self._lock:
            def _fail(exc: GuardError) -> None:
                if _always_raise:
                    raise exc
                self._handle_violation(exc)

            denial = authorize_tool_call(
                tool_name,
                blocked_tools=self.config.blocked_tools,
                allowed_tools=self.config.allowed_tools,
                policy_rules=self.config.policy_rules,
                org_id=self.config.org_id,
                agent_id=self.config.agent_id,
                session_id=self.session_id,
                model=model,
            )
            if denial:
                _fail(PolicyViolationError(f"[{self.session_id}] {denial}"))

            if self.config.enforce_text_policies:
                arg_issue = check_tool_arguments_safety(tool_name, args)
                if arg_issue:
                    _fail(PolicyViolationError(f"[{self.session_id}] {arg_issue}"))

            sig = _normalize_signature(tool_name, args)
            qsig = _quasi_signature(tool_name, args)
            self._recent_sigs.append(sig)
            self._recent_quasi_sigs.append(qsig)
            self._recent_tools.append(tool_name)
            self._calls_by_tool[tool_name] += 1

            thresh = self.config.repeat_tool_threshold
            if thresh > 0 and len(self._recent_sigs) >= thresh:
                tail = list(self._recent_sigs)[-thresh:]
                if len(set(tail)) == 1:
                    _fail(
                        LoopDetectedError(
                            f"[{self.session_id}] Loop detected: '{tool_name}' called {thresh} "
                            f"consecutive times with identical arguments ({sig})."
                        )
                    )

            win = self.config.oscillation_window
            if win >= 4 and len(self._recent_sigs) >= win:
                tail = list(self._recent_sigs)[-win:]
                if win % 2 == 0:
                    a, b = tail[0], tail[1]
                    if a != b and all(tail[i] == (a if i % 2 == 0 else b) for i in range(win)):
                        _fail(
                            LoopDetectedError(
                                f"[{self.session_id}] Oscillating loop detected across {win} calls: {a} <-> {b}."
                            )
                        )

            max_period = max(2, self.config.max_cycle_period)
            recent_list = list(self._recent_sigs)
            for period in range(2, max_period + 1):
                needed = period * 2 if period >= 3 else max(4, win)
                if len(recent_list) >= needed:
                    seg = recent_list[-needed:]
                    unit = seg[:period]
                    if len(set(unit)) == period and all(seg[i] == unit[i % period] for i in range(needed)):
                        _fail(
                            LoopDetectedError(
                                f"[{self.session_id}] Multi-step cycle (period={period}) detected: {' -> '.join(unit)}."
                            )
                        )

            qthresh = self.config.quasi_repeat_threshold
            if (
                self.config.detect_quasi_identical_loops
                and qthresh > 0
                and len(self._recent_quasi_sigs) >= qthresh
            ):
                qtail = list(self._recent_quasi_sigs)[-qthresh:]
                if len(set(qtail)) == 1:
                    _fail(
                        LoopDetectedError(
                            f"[{self.session_id}] Quasi-identical retry loop detected for '{tool_name}' "
                            f"across {qthresh} calls (only volatile keys varied)."
                        )
                    )

            fwin = self.config.tool_frequency_window
            fmax = self.config.max_same_tool_in_window
            if fwin > 0 and fmax > 0 and len(self._recent_tools) >= fmax:
                slice_tools = list(self._recent_tools)[-fwin:]
                cnt = slice_tools.count(tool_name)
                if cnt >= fmax:
                    _fail(
                        LoopDetectedError(
                            f"[{self.session_id}] Tool storm detected: '{tool_name}' invoked {cnt} times "
                            f"within last {len(slice_tools)} calls."
                        )
                    )

            return sig

    def record_turn(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        tool_name: Optional[str] = None,
        tool_args: Any = None,
        cached_input_tokens: int = 0,
        explicit_cost_usd: Optional[float] = None,
        untrusted_text: Optional[str] = None,
        *,
        cache_write_tokens: int = 0,
        extra_reasoning_tokens: int = 0,
        reasoning_tokens: int = 0,
        cost_source: Optional[CostSource] = None,
        event_id: Optional[str] = None,
    ) -> StepRecord:
        """Record an LLM turn + optional tool invocation and enforce all caps."""
        resolved_source: CostSource = cost_source or (
            "explicit" if explicit_cost_usd is not None else "provider_usage"
        )
        with self._lock:
            return self._record_turn_internal(
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
                cache_write_tokens=cache_write_tokens,
                extra_reasoning_tokens=extra_reasoning_tokens,
                reasoning_tokens=reasoning_tokens,
                tool_name=tool_name,
                tool_args=tool_args,
                explicit_cost_usd=explicit_cost_usd,
                untrusted_text=untrusted_text,
                reservation_id=None,
                cost_source=resolved_source,
                event_id=event_id,
                skip_tool_check=False,
            )

    def _record_turn_internal(
        self,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int,
        cache_write_tokens: int,
        extra_reasoning_tokens: int,
        reasoning_tokens: int,
        tool_name: Optional[str],
        tool_args: Any,
        explicit_cost_usd: Optional[float],
        untrusted_text: Optional[str],
        reservation_id: Optional[str],
        cost_source: CostSource,
        event_id: Optional[str],
        skip_tool_check: bool,
        status_override: Optional[str] = None,
        note_override: Optional[str] = None,
    ) -> StepRecord:
        # Idempotent event_id deduplication across SDK/proxy/hook layers
        if event_id and self.config.deduplicate_event_ids and event_id in self._seen_events:
            self.deduplicated_events += 1
            if reservation_id:
                self._active_reservations.pop(reservation_id, None)
                if self.shared_pool is not None:
                    self.shared_pool.release(reservation_id, session_id=self.session_id, note=f"dedup:{event_id}")
            self._append_ledger(
                "deduplicated", reservation_id, 0.0, 0, cost_source, self.step_count, f"event_id={event_id}"
            )
            if self.config.state_path:
                self.save_state()
            return self._seen_events[event_id]

        # Estimate cost BEFORE mutating step_count or popping active reservation (prevents state corruption on KeyError)
        step_cost, used_fallback = self._estimate_step_cost(
            model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_write_tokens=cache_write_tokens,
            extra_reasoning_tokens=extra_reasoning_tokens,
            explicit_cost_usd=explicit_cost_usd,
        )
        is_estimated = (
            cost_source == "mcp_traffic_estimate"
            or used_fallback
        )
        eff_output_tokens = output_tokens + extra_reasoning_tokens
        step_total_tokens = input_tokens + eff_output_tokens

        if self.shared_pool is not None:
            pool_committed = self.shared_pool.commit(
                reservation_id,
                step_cost,
                step_total_tokens,
                session_id=self.session_id,
                cost_source=cost_source,
                step_index=self.step_count + 1,
                event_id=event_id if self.config.deduplicate_event_ids else None,
            )
            if reservation_id:
                self._active_reservations.pop(reservation_id, None)
            if not pool_committed:
                self.deduplicated_events += 1
                self._append_ledger(
                    "deduplicated", reservation_id, 0.0, 0, cost_source, self.step_count, f"pool_event_id={event_id}"
                )
                if self.config.state_path:
                    self.save_state()
                return StepRecord(
                    step_index=self.step_count,
                    timestamp_utc=time.time(),
                    model=model,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    cumulative_cost_usd=round(self.total_cost_usd, 6),
                    tool_name=tool_name,
                    cost_source=cost_source,
                    is_estimated=is_estimated,
                    event_id=event_id,
                    status="deduplicated",
                    note=f"Deduplicated by shared pool for event_id={event_id}",
                    agent_id=self.config.agent_id,
                    org_id=self.config.org_id,
                )
        elif reservation_id:
            self._active_reservations.pop(reservation_id, None)

        self.step_count += 1

        # Account incurred spend & tokens FIRST so subsequent tool/policy blocks never lose incurred spend.
        self.total_input_tokens += input_tokens
        self.total_output_tokens += eff_output_tokens
        self.total_cached_tokens += cached_input_tokens
        self.total_reasoning_tokens += reasoning_tokens
        self.total_cost_usd = round(self.total_cost_usd + step_cost, 8)
        if is_estimated:
            self.estimated_mcp_cost_usd = round(self.estimated_mcp_cost_usd + step_cost, 8)
        elif cost_source in ("provider_usage", "explicit"):
            self.reported_provider_cost_usd = round(self.reported_provider_cost_usd + step_cost, 8)

        self._spend_by_model[model] = round(self._spend_by_model[model] + step_cost, 8)

        self._append_ledger(
            "commit" if reservation_id else "record",
            reservation_id,
            step_cost,
            step_total_tokens,
            cost_source,
            self.step_count,
        )

        status = status_override or "ok"
        note = note_override or ""
        error_to_raise: Optional[GuardError] = None
        sig: Optional[str] = None

        if self.step_count > self.config.max_steps:
            status = "blocked_max_steps"
            note = f"Exceeded max_steps={self.config.max_steps}"
            error_to_raise = BudgetExceededError(
                f"[{self.session_id}] Step limit exceeded ({self.step_count} > {self.config.max_steps})."
            )

        if error_to_raise is None and tool_name and not skip_tool_check:
            try:
                sig = self.check_tool_call(tool_name, tool_args, model=model, _always_raise=True)
            except GuardError as exc:
                status = "blocked_tool"
                note = str(exc)
                error_to_raise = exc
        elif tool_name and skip_tool_check:
            sig = _normalize_signature(tool_name, tool_args)

        if error_to_raise is None and untrusted_text:
            try:
                self.check_text_policy(untrusted_text, source=tool_name or "llm_context", _always_raise=True)
            except PolicyViolationError as exc:
                status = "blocked_policy"
                note = str(exc)
                error_to_raise = exc

        if error_to_raise is None and self.total_cost_usd > self.config.max_cost_usd:
            status = "blocked_budget_usd"
            note = f"Cost ${self.total_cost_usd:.4f} > cap ${self.config.max_cost_usd:.4f}"
            error_to_raise = BudgetExceededError(f"[{self.session_id}] {note}")
        elif error_to_raise is None and self.total_tokens > self.config.max_total_tokens:
            status = "blocked_budget_tokens"
            note = f"Tokens {self.total_tokens} > cap {self.config.max_total_tokens}"
            error_to_raise = BudgetExceededError(f"[{self.session_id}] {note}")

        if error_to_raise is not None and self.config.enforcement_mode != "block":
            prefix = "warn" if self.config.enforcement_mode == "warn" else "observe"
            status = f"{prefix}_{status.removeprefix('blocked_')}"

        rec = StepRecord(
            step_index=self.step_count,
            timestamp_utc=time.time(),
            model=model,
            input_tokens=input_tokens,
            output_tokens=eff_output_tokens,
            cost_usd=round(step_cost, 6),
            cumulative_cost_usd=round(self.total_cost_usd, 6),
            tool_name=tool_name,
            tool_signature=sig,
            cached_input_tokens=cached_input_tokens,
            reasoning_tokens=reasoning_tokens,
            cost_source=cost_source,
            is_estimated=is_estimated,
            event_id=event_id,
            status=status,
            note=note,
            agent_id=self.config.agent_id,
            org_id=self.config.org_id,
        )
        if event_id and self.config.deduplicate_event_ids:
            if len(self._seen_events_queue) == self._seen_events_queue.maxlen:
                old_id = self._seen_events_queue.popleft()
                self._seen_events.pop(old_id, None)
            self._seen_events_queue.append(event_id)
            self._seen_events[event_id] = rec

        self._record_step(rec)

        if error_to_raise is not None:
            self._handle_violation(error_to_raise)
        return rec

    def record_llm_response(
        self,
        response: Any,
        model: Optional[str] = None,
        tool_name: Optional[str] = None,
        tool_args: Any = None,
        explicit_cost_usd: Optional[float] = None,
        untrusted_text: Optional[str] = None,
        *,
        event_id: Optional[str] = None,
    ) -> StepRecord:
        """Record a raw OpenAI, Anthropic, Gemini, or local response object/dict."""
        usage: ExtractedUsage = extract_usage_from_response(response, model=model)
        eff_event_id = event_id or usage.response_id
        return self.record_turn(
            model=usage.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            extra_reasoning_tokens=usage.extra_reasoning_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            tool_name=tool_name,
            tool_args=tool_args,
            explicit_cost_usd=explicit_cost_usd,
            untrusted_text=untrusted_text,
            cost_source="explicit" if explicit_cost_usd is not None else "provider_usage",
            event_id=eff_event_id,
        )

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "session_id": self.session_id,
                "org_id": self.config.org_id,
                "agent_id": self.config.agent_id,
                "enforcement_mode": self.config.enforcement_mode,
                "steps": self.step_count,
                "ok_steps": self.ok_steps,
                "blocked_steps": self.blocked_steps,
                "warn_steps": self.warn_steps,
                "deduplicated_events": self.deduplicated_events,
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "total_cached_tokens": self.total_cached_tokens,
                "total_reasoning_tokens": self.total_reasoning_tokens,
                "total_tokens": self.total_tokens,
                "total_cost_usd": round(self.total_cost_usd, 6),
                "reported_provider_cost_usd": round(self.reported_provider_cost_usd, 6),
                "estimated_mcp_cost_usd": round(self.estimated_mcp_cost_usd, 6),
                "active_reservations": len(self._active_reservations),
                "reserved_cost_usd": round(self.reserved_cost_usd, 6),
                "reserved_tokens": self.reserved_tokens,
                "remaining_budget_usd": round(
                    max(0.0, self.config.max_cost_usd - self.total_cost_usd - self.reserved_cost_usd),
                    6,
                ),
                "spend_by_model_usd": {k: round(v, 6) for k, v in self._spend_by_model.items()},
                "calls_by_tool": dict(self._calls_by_tool),
            }

    def guard_loop(self, max_iterations: Optional[int] = None) -> Iterable[int]:
        """Safe iterator for agent loops that automatically honors max_steps & budget."""
        limit = min(max_iterations, self.config.max_steps) if max_iterations else self.config.max_steps
        for idx in range(1, limit + 1):
            with self._lock:
                if self.total_cost_usd + self.reserved_cost_usd > self.config.max_cost_usd:
                    exc = BudgetExceededError(
                        f"[{self.session_id}] Budget cap reached before iteration {idx}."
                    )
                    self._handle_violation(exc)
            yield idx
