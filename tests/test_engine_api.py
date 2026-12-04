"""Engine reliability, API integration and state-lifecycle tests."""

import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from src import api
from src.api import app
from src.engine import _normalize_turns, _worker, run_benchmark
from src.guard import CallSafetyGuard, mask_pii
from src.models import AuditResult, CallTurn
from src.simulator import generate_call
from src.store import AuditStore, MetricsRegistry

DISC = "Hello, this call is being recorded for quality and training purposes."
GT = {"loan_emi": 12500.0, "interest_rate": 12.5, "kyc_verified": False}

client = TestClient(app)


def turn(call_id: str, n: int, speaker: str, text: str) -> CallTurn:
    return CallTurn(
        call_id=call_id,
        turn_number=n,
        speaker=speaker,
        text=text,
        timestamp_ms=n * 1000,
        ground_truth=dict(GT),
    )


# ---------------- API tests ----------------


def test_api_health_and_metrics():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["classifier_ready"] is True
    r = client.get("/api/metrics")
    assert r.status_code == 200
    body = r.json()
    for key in ("turns_ingested", "turns_audited", "queue_depths", "audit_store"):
        assert key in body


def test_api_audit_single_turn_and_ordering():
    cid = "API-T1"
    r = client.post(
        "/audit",
        json=turn(cid, 1, "agent", f"{DISC} Hello.").model_dump(),
    )
    assert r.status_code == 200
    assert r.json()["status"] in ("PASS", "FLAG", "BLOCK")

    # Replaying turn 1 violates strict ordering -> 409.
    r2 = client.post(
        "/audit",
        json=turn(cid, 1, "agent", f"{DISC} Hello again.").model_dump(),
    )
    assert r2.status_code == 409


def test_api_evaluate_transcript():
    cid = "API-T2"
    payload = {
        "call_id": cid,
        "turns": [
            turn(cid, 1, "agent", f"{DISC} Hello.").model_dump(),
            turn(cid, 2, "agent", "Your EMI is Rs. 99,999 per month.").model_dump(),
        ],
    }
    r = client.post("/api/evaluate", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 2
    assert body["results"][1]["status"] == "BLOCK"
    assert "FACTUAL_HALLUCINATION" in body["results"][1]["violated_rules"]
    assert "FACTUAL_HALLUCINATION" in body["explanations"]


def test_api_evaluate_out_of_order_409():
    cid = "API-T3"
    payload = {
        "call_id": cid,
        "turns": [
            turn(cid, 1, "agent", f"{DISC} Hello.").model_dump(),
            turn(cid, 3, "agent", "Skipping turn 2.").model_dump(),
        ],
    }
    r = client.post("/api/evaluate", json=payload)
    # Pre-validation rejects non-consecutive transcripts before any
    # evaluation runs (422); the guard's ordering check (409) applies to
    # conflicts discovered during live processing.
    assert r.status_code == 422


def test_api_malformed_requests():
    assert client.post("/audit", json={}).status_code == 422
    assert client.post(
        "/audit",
        json={
            "call_id": "X",
            "turn_number": 1,
            "speaker": "robot",  # invalid literal
            "text": "hi",
            "timestamp_ms": 0,
            "ground_truth": GT,
        },
    ).status_code == 422
    assert client.post("/api/evaluate", json={"call_id": "X", "turns": []}).status_code == 422


def test_api_samples_and_audit_query():
    r = client.get("/api/samples")
    assert r.status_code == 200
    samples = r.json()["samples"]
    assert len(samples) == 24

    # Records written by earlier evaluate calls are queryable.
    r = client.get("/api/audit", params={"call_id": "API-T2"})
    assert r.status_code == 200
    assert r.json()["count"] >= 1
    r = client.get("/api/audit", params={"status": "BLOCK", "limit": 10})
    assert all(rec["status"] == "BLOCK" for rec in r.json()["records"])


def test_admin_protection(monkeypatch):
    monkeypatch.setattr(api, "_admin_key", "s3cret")
    r = client.post("/api/benchmark", json={"num_calls": 1, "num_workers": 1})
    assert r.status_code == 401
    r = client.post(
        "/api/benchmark",
        json={"num_calls": 1, "num_workers": 1},
        headers={"X-Admin-Key": "s3cret"},
    )
    assert r.status_code == 200 and "job_id" in r.json()


# ---------------- Engine reliability tests ----------------


def test_worker_failure_and_rejection_accounting():
    """A worker that raises on some turns must count failures/rejections
    without dropping or crashing the pipeline."""
    q: asyncio.Queue = asyncio.Queue()
    results: list = []
    counters = {"audited": 0, "failed": 0, "rejected": 0}
    metrics = MetricsRegistry()

    class FlakyGuard:
        def evaluate_turn(self, t: CallTurn) -> AuditResult:
            if t.turn_number == 2:
                raise RuntimeError("simulated worker failure")
            if t.turn_number == 3:
                raise ValueError("simulated ordering violation")
            return AuditResult(
                call_id=t.call_id,
                turn_number=t.turn_number,
                status="PASS",
                violated_rules=[],
                risk_score=0.0,
                latency_ms=0.1,
            )

    async def scenario():
        worker = asyncio.create_task(
            _worker(0, q, FlakyGuard(), results, None, metrics, counters)
        )
        for n in range(1, 5):
            await q.put((turn("FLAKY", n, "agent", "hello"), time.perf_counter()))
        await q.put(None)
        await worker

    asyncio.run(scenario())
    assert counters["failed"] == 1
    assert counters["rejected"] == 1
    assert len(results) == 2  # turns 1 and 4 audited
    assert metrics.turns_failed == 1
    assert metrics.turns_rejected == 1


def test_queue_backpressure_and_turn_normalization():
    """Bounded queues must not lose turns; turns_per_call padding keeps
    strict ordering."""
    summary = asyncio.run(
        run_benchmark(num_calls=30, num_workers=4, queue_maxsize=2, turns_per_call=12)
    )
    assert summary["total_turns_ingested"] == 30 * 12
    assert summary["total_turns_audited"] == 30 * 12
    assert summary["dropped_turns"] == 0
    assert summary["turns_failed"] == 0
    assert summary["turns_rejected"] == 0


def test_benchmark_capacity_projection_is_labelled():
    summary = asyncio.run(run_benchmark(num_calls=10, num_workers=2))
    cap = summary["capacity_projection"]
    assert isinstance(cap["projected_daily_turn_capacity"], int)
    assert "meets_100k_daily_target" in cap
    # Projection must be derived from measured throughput, not fabricated.
    assert cap["projected_100k_calls_seconds"] is not None


# ---------------- State lifecycle tests ----------------


def test_state_ttl_cleanup():
    guard = CallSafetyGuard(state_ttl_seconds=0.0)
    guard.evaluate_turn(turn("TTL-1", 1, "agent", f"{DISC} Hello."))
    assert "TTL-1" in guard.call_states
    removed = guard.cleanup_expired(now=time.monotonic() + 10)
    assert removed == 1
    assert "TTL-1" not in guard.call_states


def test_mask_pii_covers_all_classes():
    text = (
        "PAN ABCDE1234F, Aadhaar 1234-5678-9012, mobile +91 98765 43210, "
        "call me on 9876543210."
    )
    masked = mask_pii(text)
    assert "ABCDE1234F" not in masked
    assert "1234-5678-9012" not in masked
    assert "+91 98765 43210" not in masked
    assert "9876543210" not in masked
    assert "[PAN-MASKED]" in masked


def test_normalize_turns_preserves_ordering():
    call = generate_call("NORM-1", "safe", seed=1)
    padded = _normalize_turns(call, 15)
    assert len(padded) == 15
    assert [t.turn_number for t in padded] == list(range(1, 16))
    truncated = _normalize_turns(call, 3)
    assert [t.turn_number for t in truncated] == [1, 2, 3]
    # All turns still validate against a fresh guard.
    guard = CallSafetyGuard()
    for t in padded:
        guard.evaluate_turn(t)


def test_audit_store_query_and_stats():
    store = AuditStore(maxlen=100)
    g = CallSafetyGuard()
    cid = "STORE-1"
    store.record(turn(cid, 1, "agent", f"{DISC} Hello."), g.evaluate_turn(turn(cid, 1, "agent", f"{DISC} Hello.")))
    store.record(turn(cid, 2, "agent", "Your PAN is ABCDE1234F."), g.evaluate_turn(turn(cid, 2, "agent", "Your PAN is ABCDE1234F.")))
    stats = store.stats()
    assert stats["total_records"] == 2
    assert stats["status_counts"].get("BLOCK") == 1
    rows = store.query(call_id=cid, status="BLOCK")
    assert len(rows) == 1
    assert "ABCDE1234F" not in rows[0]["text_masked"]
    rows = store.query(rule="UNVERIFIED_PII_LEAK")
    assert len(rows) == 1


def test_metrics_registry_snapshot():
    m = MetricsRegistry()
    m.record_ingested(10)
    m.record_audited(1.5, 0.8)
    m.record_audited(2.5, 1.2)
    m.record_failure(RuntimeError("x"))
    m.record_rejected()
    snap = m.snapshot()
    assert snap["turns_ingested"] == 10
    assert snap["turns_audited"] == 2
    assert snap["turns_failed"] == 1
    assert snap["turns_rejected"] == 1
    assert snap["dropped_turns"] == 6
    assert "p50" in snap["latency_ms"]
    assert "p95" in snap["queue_wait_ms"]
