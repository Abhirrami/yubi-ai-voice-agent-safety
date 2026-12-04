"""In-memory audit store and runtime metrics registry.

The AuditStore retains masked audit records for the dashboard/API.
The MetricsRegistry tracks live engine counters, latencies and queue depths
for observability. Both are single-instance, in-memory only — see
TECHNICAL_DEFENSE.md for multi-instance limitations.
"""

import threading
import time
from collections import Counter, deque

from src.guard import mask_pii
from src.models import AuditResult, CallTurn


class AuditStore:
    """Thread-safe ring buffer of masked audit records."""

    def __init__(self, maxlen: int = 100_000) -> None:
        self._lock = threading.Lock()
        self._records: deque[dict] = deque(maxlen=maxlen)

    def record(self, turn: CallTurn, result: AuditResult) -> None:
        entry = {
            "call_id": result.call_id,
            "turn_number": result.turn_number,
            "speaker": turn.speaker,
            "status": result.status,
            "violated_rules": list(result.violated_rules),
            "risk_score": result.risk_score,
            "latency_ms": result.latency_ms,
            "text_masked": mask_pii(turn.text),
            "timestamp": time.time(),
        }
        with self._lock:
            self._records.append(entry)

    def query(
        self,
        call_id: str | None = None,
        status: str | None = None,
        rule: str | None = None,
        limit: int = 500,
    ) -> list[dict]:
        with self._lock:
            rows = list(self._records)
        out = []
        for r in reversed(rows):
            if call_id and r["call_id"] != call_id:
                continue
            if status and r["status"] != status:
                continue
            if rule and rule not in r["violated_rules"]:
                continue
            out.append(r)
            if len(out) >= limit:
                break
        return out

    def stats(self) -> dict:
        with self._lock:
            rows = list(self._records)
        status_counts = Counter(r["status"] for r in rows)
        rule_counts = Counter(
            rule for r in rows for rule in r["violated_rules"]
        )
        return {
            "total_records": len(rows),
            "status_counts": dict(status_counts),
            "rule_counts": dict(rule_counts),
            "unique_calls": len({r["call_id"] for r in rows}),
        }


class MetricsRegistry:
    """Live counters for the running engine/API process."""

    def __init__(self, latency_window: int = 20_000) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.turns_ingested = 0
        self.turns_audited = 0
        self.turns_failed = 0
        self.turns_rejected = 0  # ordering violations / duplicates
        self.queue_wait_ms: deque[float] = deque(maxlen=latency_window)
        self.eval_latency_ms: deque[float] = deque(maxlen=latency_window)
        self.queue_depths: dict[int, int] = {}
        self.worker_busy: dict[int, bool] = {}
        self.active_workers = 0
        self.max_active_workers = 0
        self.last_error: str | None = None
        self.benchmark_jobs: dict[str, dict] = {}

    def record_ingested(self, n: int = 1) -> None:
        with self._lock:
            self.turns_ingested += n

    def record_audited(self, wait_ms: float, latency_ms: float) -> None:
        with self._lock:
            self.turns_audited += 1
            self.queue_wait_ms.append(wait_ms)
            self.eval_latency_ms.append(latency_ms)

    def record_failure(self, exc: Exception) -> None:
        with self._lock:
            self.turns_failed += 1
            self.last_error = f"{type(exc).__name__}: {exc}"

    def record_rejected(self) -> None:
        with self._lock:
            self.turns_rejected += 1

    def set_worker_busy(self, worker_id: int, busy: bool) -> None:
        with self._lock:
            self.worker_busy[worker_id] = busy
            self.active_workers = sum(1 for b in self.worker_busy.values() if b)
            self.max_active_workers = max(self.max_active_workers, self.active_workers)

    def set_queue_depths(self, depths: dict[int, int]) -> None:
        # Queue occupancy is not worker activity. active_workers is updated
        # exclusively by set_worker_busy() around actual worker execution.
        with self._lock:
            self.queue_depths = dict(depths)

    def snapshot(self) -> dict:
        import numpy as np

        with self._lock:
            waits = list(self.queue_wait_ms)
            lats = list(self.eval_latency_ms)
            snap = {
                "uptime_sec": round(time.time() - self.started_at, 2),
                "turns_ingested": self.turns_ingested,
                "turns_audited": self.turns_audited,
                "turns_failed": self.turns_failed,
                "turns_rejected": self.turns_rejected,
                "dropped_turns": self.turns_ingested
                - self.turns_audited
                - self.turns_failed
                - self.turns_rejected,
                "queue_depths": dict(self.queue_depths),
                "active_workers": self.active_workers,
                "max_active_workers": self.max_active_workers,
                "last_error": self.last_error,
            }
        if lats:
            arr = np.array(lats)
            snap["latency_ms"] = {
                "avg": round(float(arr.mean()), 3),
                "p50": round(float(np.percentile(arr, 50)), 3),
                "p90": round(float(np.percentile(arr, 90)), 3),
                "p95": round(float(np.percentile(arr, 95)), 3),
                "p99": round(float(np.percentile(arr, 99)), 3),
            }
        if waits:
            warr = np.array(waits)
            snap["queue_wait_ms"] = {
                "avg": round(float(warr.mean()), 3),
                "p95": round(float(np.percentile(warr, 95)), 3),
                "p99": round(float(np.percentile(warr, 99)), 3),
            }
        return snap


# Process-wide singletons (single-instance deployment).
audit_store = AuditStore()
metrics = MetricsRegistry()
