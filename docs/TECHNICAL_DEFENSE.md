# Technical Defense — Problem 4: AI Voice Agent Safety & Invariant Verification

## 1. Architecture

```text
CallTurn (Pydantic)
    -> partition by hash(call_id) % N
    -> bounded asyncio.Queue
    -> worker
    -> CallSafetyGuard.evaluate_turn
    -> AuditResult
    -> AuditStore and metrics
    -> FastAPI and dashboard
```

- **Ordering:** Calls are partitioned by call ID so turns belonging to the same call are processed by the same queue. The guard additionally enforces consecutive turn numbers and rejects out-of-order turns.
- **State:** Per-call state is maintained in an in-memory OrderedDict with TTL-based cleanup. The API runs a periodic cleanup process; the guard also performs activity-triggered cleanup.
- **KYC integrity:** KYC state is updated through trusted verification state, not merely because an untrusted utterance claims that verification occurred. Prompt-injection checks are performed before KYC state transitions.
- **Two-stage verification:** Deterministic checks inspect disclosure, PII, contextual financial claims, and prompt-injection patterns. A TF-IDF (1–2 grams, sublinear term frequency) and Logistic Regression classifier provides additional abuse-tone detection. Its input is digit-normalized to reduce the influence of numbers.
- **Policy:** Critical deterministic violations such as unverified PII exposure, financial hallucination, prompt injection, and abusive tone result in BLOCK. A missing disclosure can result in FLAG. A classifier score cannot override a critical deterministic violation.
- **User turns:** User-spoken information is distinguished from agent disclosures so that the system does not automatically treat user-provided PII as an agent leak.

## 2. Mathematical and Rule Validation

- **Currency:** Currency expressions are parsed and normalized before comparison. The surrounding financial context selects the relevant reference field, such as loan EMI, principal, total due, or late fee. Unrelated amounts are not automatically treated as EMI.
- **Interest rate:** Numeric or written percentages are checked against the configured interest-rate reference only when the surrounding context indicates an interest-rate claim.
- **PII:** Detection patterns cover identifiers and sensitive values such as PAN, Aadhaar, mobile numbers, email addresses, IFSC codes, payment-card details, OTPs, CVVs, account identifiers, and secrets.
- **Risk score:** The result combines rule severity with the classifier score. Deterministic BLOCK and FLAG outcomes retain their minimum severity and cannot be reduced by a low classifier score.

## 3. Concurrency and Failure Model

- **Bounded queues:** Finite asyncio queues provide backpressure when producers submit work faster than workers can process it.
- **Per-call ordering:** Queue partitioning and turn-number validation protect the ordering of each call's dialogue.
- **Worker accounting:** Ordering or duplicate-turn rejections are counted as rejected. Unexpected processing exceptions are counted as failed. The benchmark checks that every ingested turn is accounted for:

  `ingested == audited + failed + rejected`

- **Event-loop responsiveness:** asyncio.to_thread moves synchronous guard processing off the event loop.
- **Synchronization:** Per-call synchronization protects API state transitions, while the audit store uses thread-safe operations for record and metric updates.
- **Failure visibility:** Worker errors are recorded rather than silently discarded.

## 4. Performance (Measured, Not Projected)

A verified sample run using Python 3.11.9 on Windows processed 1,000 synthetic calls containing 9,000 turns.

| Metric | Measured result |
|---|---:|
| Calls | 1,000 |
| Turns | 9,000 |
| Failed / rejected / dropped | 0 / 0 / 0 |
| Throughput | 1,242.9 turns/sec |
| Average processing latency | 0.632 ms |
| P50 latency | 0.856 ms |
| P90 latency | 1.292 ms |
| P95 latency | 1.535 ms |
| P99 latency | 2.137 ms |

The labeled synthetic evaluation contains 24 predefined cases: 12 safe and 12 adversarial. All 24 were classified as expected, producing precision, recall, F1-score, and accuracy of 1.000 on this dataset. This small evaluation does not establish real-world or out-of-sample accuracy.

These figures describe synthetic audit-processing performance. They are not end-to-end voice-agent latency or proof of production capacity.

## 5. Limitations and Likely Evaluator Questions

- **Single instance:** Call state, audit records, metrics, and benchmark jobs are stored in process memory. Multi-instance deployment requires shared state, durable storage, and coordinated processing.
- **Classifier scope:** TF-IDF with Logistic Regression is lightweight and explainable, but may miss subtle contextual or semantic abuse. Broader out-of-sample evaluation is required before production use.
- **Ordering across instances:** Current ordering guarantees apply within the running application. A distributed deployment would require partitioned messaging keyed by call ID and shared coordination.
- **PII masking:** Sensitive values are masked at relevant audit and output boundaries. Raw request text necessarily exists transiently in process memory during processing.
- **Administrative endpoints:** Administrative benchmark and test operations require ADMIN_API_KEY and fail closed when the key is absent. Production deployment should use TLS and appropriate secret management.
- **Scale:** The synthetic benchmark does not demonstrate 100,000 daily production calls. A production deployment would require load testing with realistic concurrency, persistence, monitoring, and failure scenarios.

## 6. Testing

The current automated test suite reports 68 passing tests. Coverage includes invariant enforcement, strict ordering, transcript validation, prevention of partial writes, KYC transitions, user-versus-agent PII handling, contextual financial checks, PII detection and masking, prompt injection, worker failure and rejection accounting, bounded queue behavior, metrics, TTL cleanup, and API integration.

The labeled evaluation suite contains 24 predefined synthetic cases. Its perfect result applies only to those cases and should not be interpreted as a guarantee of generalization.

Docker build and runtime were not verified in the review environment because Docker CLI was unavailable. The repository also includes a fully pinned dependency lockfile for reproducible Python dependency installation.
