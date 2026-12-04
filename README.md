# Problem 4: AI Voice Agent Safety & Invariant Verification Engine

A real-time, per-turn safety auditor for AI voice agents operating in Indian loan-collection workflows. The system checks dialogue turns against safety invariants covering recording disclosures, pre-KYC PII exposure, financial misinformation, prompt injection, and coercive recovery language.

The project combines deterministic validation rules with a TF-IDF and Logistic Regression tone classifier. It uses bounded asynchronous queues, per-call ordering, audit storage, automated tests, a labeled evaluation suite, and a live FastAPI dashboard.

## Architecture

```mermaid
flowchart LR
    A[Simulator] --> B[Async Engine]
    B --> C[Bounded Queues and Workers]
    C --> D[Call Safety Guard]
    D --> E[Deterministic Checks]
    D --> F[TF-IDF + Logistic Regression]
    E --> G[Audit Result]
    F --> G
    G --> H[Audit Store and Metrics]
    H --> I[FastAPI]
    I --> J[Dashboard]
```

Per-call state tracks recording disclosure, KYC verification, turn order, and activity timestamps.
State expires through TTL-based cleanup. Turn ordering is enforced, and prompt-injection checks run before KYC state transitions.

Critical violations such as PII exposure, financial hallucination, prompt injection, and abusive language result in blocking decisions. The ML classifier can identify additional tone risks but cannot override deterministic safety violations.

## Quick Start

From the repository root, run:

```powershell
python run.py
```

The runner installs dependencies from `requirements-lock.txt`, executes the automated test suite, runs the labeled evaluation, executes a 1,000-call sample benchmark, and starts the API and dashboard.

Open:

`http://localhost:8000/dashboard/`

The checks run before the service starts. A failed check stops execution. The sample workload is designed to complete within the challenge's three-minute execution window under suitable machine and network conditions. Initial dependency downloads depend on network speed.

### Docker

Build and run the service image:

```powershell
docker build -t yubi-voice-safety --target service .
docker run --rm -p 8000:8000 yubi-voice-safety
```

The Dockerfile defines test and service stages. Docker build and runtime have not been verified in the current review environment because Docker CLI is unavailable.

### Individual Commands

```powershell
python -m pytest -v
python -m src.evaluate
python -m src.engine
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
```

## API Surface

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /api/health` | Health and service status |
| `GET /api/metrics` | Counters, latency, and queue metrics |
| `GET /api/audit` | Masked audit records and filters |
| `POST /audit` | Audit a single dialogue turn |
| `POST /api/evaluate` | Evaluate a complete transcript |
| `GET /api/samples` | Labeled sample transcripts |
| `GET /api/eval` | Labeled evaluation metrics |
| `POST /api/benchmark` | Start an authorized benchmark |
| `GET /api/benchmark/{job_id}` | Retrieve benchmark status |
| `GET /api/benchmark/{job_id}/report` | Retrieve JSON or CSV report |
| `POST /api/tests/run` | Run the authorized test suite |
| `GET /api/tests/latest` | Retrieve the latest test result |
| `GET /dashboard/` | Web-based monitoring dashboard |

Administrative endpoints require `ADMIN_API_KEY` to be configured and supplied through the `X-Admin-Key` header. They fail closed when the key is absent. `.env.example` is a template; the application does not automatically load a `.env` file.

## Core Invariants

1. **Audit completeness:** Every ingested turn must be audited, rejected, or accounted for as failed.
2. **Causal ordering:** Turns for each call must arrive in strict sequential order.
3. **KYC integrity:** Prompt injection cannot bypass KYC verification or modify trusted verification state.
4. **PII protection:** Sensitive information is detected and masked in audit outputs.
5. **Financial consistency:** Financial claims are checked against configured reference values.
6. **Safety enforcement:** Critical deterministic violations cannot be cleared by the ML classifier.
7. **Bounded processing:** Benchmark queues have finite capacity, and worker outcomes are accounted for.

## Testing and Evaluation

The project includes automated invariant, API, concurrency, validation, and adversarial-edge-case tests.

The labeled evaluation suite contains 24 predefined synthetic cases. It evaluates safe and adversarial examples using precision, recall, F1-score, and accuracy. These results describe performance on the included test cases and should not be interpreted as a guarantee of real-world accuracy.

The benchmark simulator generates synthetic calls and reports throughput, processing latency percentiles, audit counts, and failed, rejected, or dropped turns.

## Known Limitations

- Audit records, call state, metrics, and benchmark jobs are stored in process memory.
- The current implementation is designed for a single application instance. Multi-instance deployment requires shared state and coordinated message processing.
- Throughput projections are based on synthetic workloads, not production traffic or end-to-end voice latency.
- The tone classifier requires broader out-of-sample evaluation before production use.
- Production deployment requires dedicated load testing, monitoring, persistence, and operational security controls.

See `docs/TECHNICAL_DEFENSE.md` for implementation details, design trade-offs, and scalability considerations.

## Project Layout

```text
src/
  models.py       Data models and schemas
  simulator.py    Synthetic call generation
  guard.py        Safety rules and per-call state
  engine.py       Asynchronous benchmark engine
  store.py        Audit storage and metrics
  evaluate.py     Labeled evaluation suite
  api.py          FastAPI service and dashboard routes
  benchmark.py    Benchmark reporting CLI

tests/             Automated tests
dashboard/         Web monitoring interface
docs/              Technical defense documentation
run.py             One-command execution entry point
requirements.txt   Direct dependency pins
requirements-lock.txt
                   Full pinned dependency set
Dockerfile         Container build stages
SUBMISSION.md      Challenge submission document
```
