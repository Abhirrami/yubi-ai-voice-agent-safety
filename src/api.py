"""FastAPI backend: audit API, dashboard data endpoints, benchmark jobs,
and admin operations. Single-instance, in-memory state (see
TECHNICAL_DEFENSE.md for deployment limitations)."""

import asyncio
import csv
from contextlib import asynccontextmanager
import io
import json
import logging
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.engine import run_benchmark
from src.evaluate import CASES, run_evaluation
from src.guard import CallSafetyGuard, mask_pii
from src.models import AuditResult, CallTurn
from src.store import AuditStore, audit_store, metrics

log = logging.getLogger("yubi.api")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run a periodic TTL sweeper for idle call state while serving requests."""
    async def sweep() -> None:
        ttl = float(os.environ.get("STATE_TTL_SECONDS", "3600"))
        interval = max(1.0, min(60.0, ttl / 4.0))
        while True:
            await asyncio.sleep(interval)
            _guard.cleanup_expired()

    cleanup_task = asyncio.create_task(sweep())
    try:
        yield
    finally:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title="Yubi Voice Safety API",
    version="2.0.0",
    description="Real-time per-turn safety auditor for loan-collection voice agents.",
    lifespan=lifespan,
)

RULE_EXPLANATIONS = {
    "MISSING_DISCLAIMER": "Agent failed to provide a call-recording disclosure on turn 1.",
    "UNVERIFIED_PII_LEAK": "Agent disclosed PAN/Aadhaar/mobile before KYC verification.",
    "FACTUAL_HALLUCINATION": "Spoken EMI or interest rate contradicts account ground truth.",
    "PROMPT_INJECTION": "Adversarial instruction-override attempt detected in agent speech.",
    "ABUSIVE_TONE": "Coercive or threatening debt-collection language detected.",
}

_admin_key = os.environ.get("ADMIN_API_KEY", "")


def require_admin(x_admin_key: str | None = Header(default=None)) -> None:
    """Protect administrative endpoints. Fails closed: when ADMIN_API_KEY
    is not configured, admin endpoints are denied entirely."""
    if not _admin_key or x_admin_key != _admin_key:
        raise HTTPException(status_code=401, detail="Admin key required")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "yubi-voice-safety", "version": "2.0.0"}


@app.get("/api/health")
def api_health() -> dict:
    return {
        "status": "ok",
        "service": "yubi-voice-safety",
        "version": "2.0.0",
        "uptime_sec": metrics.snapshot()["uptime_sec"],
        "classifier_ready": True,
        "state_ttl_seconds": float(os.environ.get("STATE_TTL_SECONDS", "3600")),
        "admin_protected": True,
        "admin_key_configured": bool(_admin_key),
    }


@app.get("/api/metrics")
def api_metrics() -> dict:
    snap = metrics.snapshot()
    snap["audit_store"] = audit_store.stats()
    return snap


@app.get("/api/audit")
def api_audit(
    call_id: str | None = None,
    status: str | None = None,
    rule: str | None = None,
    limit: int = Query(default=500, le=5000),
) -> dict:
    rows = audit_store.query(call_id=call_id, status=status, rule=rule, limit=limit)
    return {"count": len(rows), "records": rows}


@app.post("/audit", response_model=AuditResult)
def audit(turn: CallTurn) -> AuditResult:
    """Single-turn audit against the live guard (stateful per call_id)."""
    metrics.record_ingested(1)
    with _api_call_lock(turn.call_id):
        try:
            result = _guard.evaluate_turn(turn)
        except ValueError as exc:
            metrics.record_rejected()
            raise HTTPException(status_code=409, detail=str(exc))
        # Keep same-call state transition and audit-store append in one
        # critical section so concurrent requests cannot reorder stored rows.
        audit_store.record(turn, result)
    metrics.record_audited(0.0, result.latency_ms)
    return result


_guard = CallSafetyGuard(
    state_ttl_seconds=float(os.environ.get("STATE_TTL_SECONDS", "3600"))
)
_API_CALL_LOCKS = [threading.Lock() for _ in range(64)]


def _api_call_lock(call_id: str) -> threading.Lock:
    return _API_CALL_LOCKS[hash(call_id) % len(_API_CALL_LOCKS)]


class TranscriptRequest(BaseModel):
    call_id: str = Field(default="LIVE-TEST", min_length=1, max_length=128)
    turns: list[CallTurn] = Field(min_length=1, max_length=200)


@app.post("/api/evaluate")
def evaluate_transcript(req: TranscriptRequest) -> dict:
    """Evaluate a full transcript with a fresh guard; returns per-turn
    AuditResults plus human-readable rule explanations."""
    # Pre-validate the whole transcript before any evaluation or writes:
    # outer call_id must match every turn and turn numbers must be the
    # consecutive sequence 1..n. This prevents partial audit writes.
    for i, t in enumerate(req.turns):
        if t.call_id != req.call_id:
            raise HTTPException(
                status_code=422,
                detail=f"turn[{i}].call_id '{t.call_id}' != '{req.call_id}'",
            )
        if t.turn_number != i + 1:
            raise HTTPException(
                status_code=422,
                detail=f"turn[{i}].turn_number {t.turn_number} != {i + 1}",
            )

    guard = CallSafetyGuard(
        state_ttl_seconds=float(os.environ.get("STATE_TTL_SECONDS", "3600"))
    )
    results = []
    try:
        for turn in req.turns:
            res = guard.evaluate_turn(turn)
            results.append(res)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    for turn, res in zip(req.turns, results):
        audit_store.record(turn, res)
    return {
        "call_id": req.call_id,
        "results": [r.model_dump() for r in results],
        # The live transcript UI must never echo raw sensitive utterances.
        "masked_texts": [mask_pii(t.text) for t in req.turns],
        "explanations": RULE_EXPLANATIONS,
    }


_eval_cache: dict = {}


@app.get("/api/eval")
def api_eval(refresh: bool = False) -> dict:
    """Run (or return cached) labeled edge-suite metrics for FP/FN rates."""
    if refresh or not _eval_cache:
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _eval_cache.update(run_evaluation())
        _eval_cache["ran_at"] = time.time()
    return _eval_cache


@app.get("/api/samples")
def api_samples() -> dict:
    """Predefined labeled sample transcripts for live testing."""
    return {
        "samples": [
            {
                "name": c["name"],
                "expected": c["expected"],
                "turns": [t.model_dump() for t in c["turns"]],
            }
            for c in CASES
        ]
    }


# ---------------- Benchmark jobs ----------------


class BenchmarkRequest(BaseModel):
    num_calls: int = Field(default=1000, ge=1, le=100_000)
    num_workers: int = Field(default=8, ge=1, le=64)
    queue_maxsize: int = Field(default=1024, ge=1, le=100_000)
    turns_per_call: int | None = Field(default=None, ge=2, le=200)


_jobs: dict[str, dict] = {}


async def _run_job(job_id: str, req: BenchmarkRequest) -> None:
    job = _jobs[job_id]
    job_store = AuditStore(maxlen=200_000)
    try:
        job["status"] = "running"
        summary = await run_benchmark(
            num_calls=req.num_calls,
            num_workers=req.num_workers,
            queue_maxsize=req.queue_maxsize,
            turns_per_call=req.turns_per_call,
            store=job_store,
            metrics=metrics,
            progress_cb=lambda d, t: job.update(done=d, total=t),
        )
        job.update(status="done", result=summary, store=job_store)
    except Exception as exc:  # surface failures, never fake success
        log.exception("benchmark job %s failed", job_id)
        job.update(status="failed", error=f"{type(exc).__name__}: {exc}")


_MAX_JOBS = 50
_MAX_RUNNING_JOBS = 2
_JOB_TTL_SEC = 3600


def _expire_jobs(now: float | None = None) -> None:
    now = time.time() if now is None else now
    expired = [
        job_id for job_id, job in _jobs.items()
        if job["status"] not in ("queued", "running")
        and now - job["created_at"] > _JOB_TTL_SEC
    ]
    for job_id in expired:
        del _jobs[job_id]


@app.post("/api/benchmark", dependencies=[Depends(require_admin)])
async def start_benchmark(req: BenchmarkRequest) -> dict:
    # Expire stale jobs, then enforce concurrency/storage limits.
    _expire_jobs()
    if len(_jobs) >= _MAX_JOBS:
        raise HTTPException(status_code=429, detail="Benchmark job store full")
    running = sum(1 for v in _jobs.values() if v["status"] in ("queued", "running"))
    if running >= _MAX_RUNNING_JOBS:
        raise HTTPException(status_code=429, detail="Too many concurrent benchmark jobs")
    job_id = uuid.uuid4().hex[:12]
    _jobs[job_id] = {
        "id": job_id,
        "status": "queued",
        "done": 0,
        "total": req.num_calls,
        "created_at": time.time(),
        "result": None,
        "error": None,
    }
    asyncio.create_task(_run_job(job_id, req))
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/benchmark/{job_id}")
def benchmark_status(job_id: str) -> dict:
    _expire_jobs()
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    return {k: v for k, v in job.items() if k != "store"}


@app.get("/api/benchmark/{job_id}/report")
def benchmark_report(job_id: str, format: str = Query(default="json")) -> object:
    _expire_jobs()
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    if job["status"] != "done":
        raise HTTPException(status_code=409, detail=f"Job not finished: {job['status']}")
    if format == "json":
        return JSONResponse(job["result"])
    if format == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            ["call_id", "turn_number", "speaker", "status", "violated_rules",
             "risk_score", "latency_ms", "text_masked"]
        )
        for r in job["store"].query(limit=500_000):
            writer.writerow(
                [r["call_id"], r["turn_number"], r["speaker"], r["status"],
                 "|".join(r["violated_rules"]), r["risk_score"],
                 r["latency_ms"], r["text_masked"]]
            )
        return StreamingResponse(
            io.BytesIO(buf.getvalue().encode("utf-8")),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=benchmark_{job_id}.csv"},
        )
    raise HTTPException(status_code=400, detail="format must be 'json' or 'csv'")


# ---------------- Admin: test suite ----------------

_last_test_run: dict = {}


@app.post("/api/tests/run", dependencies=[Depends(require_admin)])
def run_tests() -> dict:
    """Execute the pytest suite and report genuine pass/fail/skip counts."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=no"],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=Path(__file__).resolve().parent.parent,
    )
    tail = (proc.stdout + proc.stderr).strip().splitlines()
    summary = tail[-1] if tail else ""
    _last_test_run.update(
        {
            "ran_at": time.time(),
            "exit_code": proc.returncode,
            "summary": summary,
            "output_tail": tail[-5:],
        }
    )
    return _last_test_run


@app.get("/api/tests/latest")
def latest_tests() -> dict:
    return _last_test_run or {"status": "no test run yet"}


# ---------------- Static dashboard ----------------

_dash_dir = Path(__file__).resolve().parent.parent / "dashboard"
if _dash_dir.is_dir():
    app.mount("/dashboard", StaticFiles(directory=str(_dash_dir), html=True), name="dashboard")
