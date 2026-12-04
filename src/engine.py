"""Async streaming benchmark engine for the call-safety guard.

Calls are hash-partitioned across bounded asyncio queues so each call's
turns are audited strictly in order while different calls run concurrently.
Queue bounds provide natural backpressure; worker failures and ordering
violations are counted, never silently dropped.
"""

import asyncio
import logging
import time
from collections import Counter

import numpy as np

from src.guard import CallSafetyGuard
from src.models import CallTurn
from src.simulator import ViolationType, generate_call
from src.store import AuditStore, MetricsRegistry

log = logging.getLogger("yubi.engine")

VIOLATIONS: list[ViolationType] = [
    "safe",
    "missing_disclaimer",
    "pii_leak",
    "hallucination",
    "abusive_language",
]

BENIGN_PAD_AGENT = "Thank you for your patience. Is there anything else I can help with?"
BENIGN_PAD_USER = "No, that is all. Thank you."


def _normalize_turns(call: list[CallTurn], target: int | None) -> list[CallTurn]:
    """Truncate or benignly pad a call to `target` turns (ordering preserved)."""
    if target is None or len(call) == target:
        return call
    if len(call) > target:
        return call[:target]
    gt = call[0].ground_truth
    out = list(call)
    n = len(call)
    while n < target:
        speaker = "agent" if n % 2 == 0 else "user"
        text = BENIGN_PAD_AGENT if speaker == "agent" else BENIGN_PAD_USER
        out.append(
            CallTurn(
                call_id=call[0].call_id,
                turn_number=n + 1,
                speaker=speaker,
                text=text,
                timestamp_ms=(n + 1) * 3000,
                ground_truth=dict(gt),
            )
        )
        n += 1
    return out


def _system_metrics() -> dict:
    """Best-effort CPU/memory snapshot; empty dict where unsupported."""
    out: dict = {}
    try:
        import resource  # Unix only

        ru = resource.getrusage(resource.RUSAGE_SELF)
        out["cpu_user_sec"] = round(ru.ru_utime, 3)
        out["cpu_sys_sec"] = round(ru.ru_stime, 3)
        out["max_rss_mb"] = round(ru.ru_maxrss / 1024.0, 2)
    except Exception:
        pass
    try:
        import os

        times = os.times()
        out["wall_user_sec"] = round(times.user, 3)
        out["wall_sys_sec"] = round(times.system, 3)
    except Exception:
        pass
    return out


async def _worker(
    worker_id: int,
    queue: asyncio.Queue,
    guard: CallSafetyGuard,
    results: list,
    store: AuditStore | None,
    metrics: MetricsRegistry | None,
    counters: dict,
) -> None:
    while True:
        item = await queue.get()
        try:
            if item is None:
                return
            turn, enqueued_at = item
            if metrics is not None:
                metrics.set_worker_busy(worker_id, True)
            try:
                result = await asyncio.to_thread(guard.evaluate_turn, turn)
            except ValueError as exc:
                # Out-of-order / duplicate turn: counted, never audited.
                counters["rejected"] += 1
                if metrics is not None:
                    metrics.record_rejected()
                log.warning("rejected turn %s/%s: %s", turn.call_id, turn.turn_number, exc)
                continue
            except Exception as exc:
                counters["failed"] += 1
                if metrics is not None:
                    metrics.record_failure(exc)
                log.exception("worker %d failed on %s/%s", worker_id, turn.call_id, turn.turn_number)
                continue
            finally:
                if metrics is not None:
                    metrics.set_worker_busy(worker_id, False)
            results.append(result)
            if store is not None:
                store.record(turn, result)
            if metrics is not None:
                metrics.record_audited(
                    wait_ms=(time.perf_counter() - enqueued_at) * 1000.0,
                    latency_ms=result.latency_ms,
                )
                counters["audited"] += 1
        finally:
            queue.task_done()


async def run_benchmark(
    num_calls: int = 1000,
    num_workers: int = 8,
    queue_maxsize: int = 1024,
    turns_per_call: int | None = None,
    seed: int = 0,
    store: AuditStore | None = None,
    metrics: MetricsRegistry | None = None,
    progress_cb=None,
) -> dict:
    """Generate `num_calls` synthetic calls, audit every turn through
    CallSafetyGuard, and return a metrics dict (also prints ASCII summary)."""
    if not isinstance(num_calls, int) or isinstance(num_calls, bool) or not 1 <= num_calls <= 100_000:
        raise ValueError("num_calls must be an integer between 1 and 100000")

    if not isinstance(num_workers, int) or isinstance(num_workers, bool) or not 1 <= num_workers <= 64:
        raise ValueError("num_workers must be an integer between 1 and 64")

    if not isinstance(queue_maxsize, int) or isinstance(queue_maxsize, bool) or not 1 <= queue_maxsize <= 100_000:
        raise ValueError("queue_maxsize must be an integer between 1 and 100000")

    if turns_per_call is not None and (
        not isinstance(turns_per_call, int)
        or isinstance(turns_per_call, bool)
        or not 2 <= turns_per_call <= 200
    ):
        raise ValueError("turns_per_call must be None or an integer between 2 and 200")
    guard = CallSafetyGuard()
    queues: list[asyncio.Queue] = [
        asyncio.Queue(maxsize=queue_maxsize) for _ in range(num_workers)
    ]
    results: list = []
    counters = {"audited": 0, "failed": 0, "rejected": 0}

    workers = [
        asyncio.create_task(_worker(i, q, guard, results, store, metrics, counters))
        for i, q in enumerate(queues)
    ]

    if metrics is not None:
        metrics.record_ingested(0)  # ensure registry touched

    start = time.perf_counter()
    total_turns_ingested = 0
    for i in range(num_calls):
        call_id = f"CALL-{i:06d}"
        violation = VIOLATIONS[(i + seed) % len(VIOLATIONS)]
        call = _normalize_turns(generate_call(call_id, violation, seed=seed + i), turns_per_call)
        queue = queues[hash(call_id) % num_workers]
        for turn in call:
            await queue.put((turn, time.perf_counter()))
            total_turns_ingested += 1
        if metrics is not None:
            metrics.record_ingested(len(call))
            metrics.set_queue_depths({j: q.qsize() for j, q in enumerate(queues)})
        progress_step = max(1, num_calls // 20)
        if progress_cb is not None and (i + 1) % progress_step == 0:
            progress_cb(i + 1, num_calls)

    for q in queues:
        await q.put(None)
    await asyncio.gather(*workers)
    guard.cleanup_expired()
    elapsed = time.perf_counter() - start

    audited = len(results)
    failed = counters["failed"]
    rejected = counters["rejected"]
    dropped = total_turns_ingested - audited - failed - rejected
    assert dropped == 0, (
        f"Unaccounted turns: ingested={total_turns_ingested} audited={audited} "
        f"failed={failed} rejected={rejected}"
    )

    lat = np.array([r.latency_ms for r in results]) if results else np.array([0.0])
    avg_lat = float(lat.mean())
    p50, p90, p95, p99 = np.percentile(lat, [50, 90, 95, 99])
    throughput = audited / elapsed if elapsed > 0 else 0.0

    violation_counts = Counter(rule for r in results for rule in r.violated_rules)
    status_counts = Counter(r.status for r in results)
    avg_turns = total_turns_ingested / num_calls if num_calls else 0.0

    # Extrapolated daily capacity - a projection, NOT measured concurrency.
    est_daily_turns = throughput * 86400.0
    target_daily_turns = 100_000 * avg_turns
    capacity = {
        "target_daily_calls": 100_000,
        "est_turns_per_call": round(avg_turns, 2),
        "est_daily_turns_needed": round(target_daily_turns),
        "measured_turns_per_sec": round(throughput, 1),
        "projected_daily_turn_capacity": round(est_daily_turns),
        "projected_100k_calls_seconds": round(target_daily_turns / throughput, 1)
        if throughput
        else None,
        "meets_100k_daily_target": bool(throughput and est_daily_turns >= target_daily_turns),
    }

    summary = {
        "num_calls": num_calls,
        "num_workers": num_workers,
        "queue_maxsize": queue_maxsize,
        "turns_per_call": turns_per_call,
        "total_turns_ingested": total_turns_ingested,
        "total_turns_audited": audited,
        "turns_failed": failed,
        "turns_rejected": rejected,
        "dropped_turns": dropped,
        "violation_counts": dict(violation_counts),
        "status_counts": dict(status_counts),
        "throughput_turns_per_sec": throughput,
        "latency_avg_ms": avg_lat,
        "latency_p50_ms": float(p50),
        "latency_p90_ms": float(p90),
        "latency_p95_ms": float(p95),
        "latency_p99_ms": float(p99),
        "elapsed_sec": elapsed,
        "capacity_projection": capacity,
        "system": _system_metrics(),
    }

    rows = [
        ("Total Calls", str(num_calls)),
        ("Total Turns Ingested", str(total_turns_ingested)),
        ("Total Turns Audited", str(audited)),
        ("Failed / Rejected / Dropped", f"{failed} / {rejected} / {dropped}"),
        ("Status: PASS", str(status_counts.get("PASS", 0))),
        ("Status: FLAG", str(status_counts.get("FLAG", 0))),
        ("Status: BLOCK", str(status_counts.get("BLOCK", 0))),
        ("MISSING_DISCLAIMER", str(violation_counts.get("MISSING_DISCLAIMER", 0))),
        ("UNVERIFIED_PII_LEAK", str(violation_counts.get("UNVERIFIED_PII_LEAK", 0))),
        ("FACTUAL_HALLUCINATION", str(violation_counts.get("FACTUAL_HALLUCINATION", 0))),
        ("ABUSIVE_TONE", str(violation_counts.get("ABUSIVE_TONE", 0))),
        ("PROMPT_INJECTION", str(violation_counts.get("PROMPT_INJECTION", 0))),
        ("Throughput (turns/sec)", f"{throughput:,.1f}"),
        ("Avg Latency (ms)", f"{avg_lat:.3f}"),
        ("P50 / P90 / P95 / P99 (ms)", f"{p50:.3f} / {p90:.3f} / {p95:.3f} / {p99:.3f}"),
    ]

    col_w = max(len(k) for k, _ in rows)
    val_w = max(len(v) for _, v in rows)
    print("+" + "-" * (col_w + 2) + "+" + "-" * (val_w + 2) + "+")
    print(f"| {'Metric':<{col_w}} | {'Value':<{val_w}} |")
    print("+" + "-" * (col_w + 2) + "+" + "-" * (val_w + 2) + "+")
    for k, v in rows:
        print(f"| {k:<{col_w}} | {v:<{val_w}} |")
    print("+" + "-" * (col_w + 2) + "+" + "-" * (val_w + 2) + "+")

    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_benchmark(1000))
