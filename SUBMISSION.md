# Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:**  Abhirrami M
**Institution & Roll Identifier:**  College of Engineering Guindy, Anna University | 2023103070
**GitHub Repository Link:** https://github.com/Abhirrami/yubi-ai-voice-agent-safety
**Target Commit Hash:**  Provided separately in the submission portal
## 1. Problem Definition

Autonomous voice agents in loan-collection workflows must be continuously audited for policy violations and safety breaches. Critical risks include missing recording disclosures, exposure of personal information before KYC verification, incorrect financial statements, prompt injection, and coercive recovery language. The challenge requires a validation framework designed with the stated scale of 100,000 daily calls in mind.

## 2. Solution Approach with Use Case

The system audits dialogue turns using a stateful per-call safety guard. Deterministic rules validate recording disclosure, KYC-gated PII handling, contextual financial claims, prompt injection, and abusive or coercive language. A TF-IDF and Logistic Regression classifier provides additional tone-risk detection. Results are categorized as PASS, FLAG, or BLOCK with associated rule identifiers.

The asynchronous benchmark processes multiple calls concurrently while preserving turn order within each call. A FastAPI service exposes audit, evaluation, benchmark, and monitoring functionality.

## 3. User Interface Design

The web dashboard provides Overview, Safety Analytics, Call Audit Explorer, Live Transcript Testing, Benchmark Lab, Test Suite Explorer, and System Health views. It supports reviewing audit outcomes, inspecting metrics, testing transcripts, and viewing benchmark and test results. Sensitive values are masked at relevant output boundaries.

## 4. System Architecture & Technical Approach

The implementation uses Python, Pydantic, FastAPI, bounded asyncio queues, asynchronous workers, per-call synchronization, and an in-memory state store with TTL cleanup. The audit store maintains masked records and metrics. Compiled regular expressions support deterministic checks, while scikit-learn TF-IDF and Logistic Regression provide tone classification.

Financial amounts are checked against contextual fields such as EMI, principal, total due, and late fee. Percentages are evaluated in interest-rate context. Critical deterministic violations cannot be overridden by the ML classifier.

## 5. Invariants, Concurrency & Edge Conditions

The benchmark accounts for every ingested turn using the invariant:

`ingested == audited + failed + rejected`

Turn ordering is enforced per call. Transcript validation occurs before audit-store writes. Same-call operations are synchronized, while different calls can be processed concurrently. Prompt-injection checks are performed before trusted KYC state transitions. The implementation also handles malformed inputs, queue pressure, worker failures, PII masking, and state expiry.

The automated test suite currently reports 68 passing tests. State and audit storage are process-local, so the current implementation is intended for single-instance execution.

## 6. Empirical Benchmarks & Performance Metrics

In a 1,000-call synthetic benchmark comprising 9,000 turns, the system audited all turns with zero failures, rejections, or dropped turns. Measured throughput was 1,242.9 turns/second, with average processing latency of 0.632 ms. P50, P90, P95, and P99 latencies were 0.856 ms, 1.292 ms, 1.535 ms, and 2.137 ms respectively. These figures represent local synthetic audit-processing performance, not end-to-end voice latency or production capacity.
## 7. Trade-Off Analysis & Scalability Limits

Deterministic rules and lightweight linear classification provide explainable, low-latency CPU-based checks, but may miss subtle semantic risks. The in-memory stores and per-process synchronization limit deployment to a single application instance. At 10× scale, queue contention, state management, and memory usage would require attention. A production design would use partitioned messaging, shared state, durable audit storage, distributed coordination, and dedicated load testing.

## 8. AI Assistance Audit Log

Development utilities used: ChatGPT (OpenAI) and Windsurf AI Mode (model as configured in the editor). An earlier implementation treated unlabeled currency amounts as EMI and did not apply all detected PII classes consistently to the KYC leak invariant. Source inspection identified these gaps. Contextual financial-field matching and additional PII regression tests were used to address them. AI-generated suggestions were reviewed and tested rather than accepted without verification.
