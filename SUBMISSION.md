**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Ananth S Mahadev
**Institution & Roll Identifier:** VIT Chennai | 23BRS1015
**GitHub Repository Link:** https://github.com/A-SM20/SecureVoice
**Target Commit Hash:** d5b4445df8057cb0323ff0050cb087bf8597b535 (CI-verified code/docs snapshot; HEAD records this hash)

---

## 1. Problem Definition
Autonomous voice agents operating at 100,000+ daily calls (~2M–4M turns/day) risk accidental PII leakage, sensitive disclosures before identity verification, brute-force authentication bypasses, out-of-bounds tool calls, and prompt injections masked by noisy speech-to-text (ASR) transcripts. Auditing every turn with a large LLM is cost-prohibitive, non-deterministic, and violates tail-latency SLAs. The goal is a deterministic, reproducible, offline-capable verification system enforcing hard safety invariants at high throughput.

## 2. Solution Approach with Use Case
SecureVoice implements a **3-tier verification funnel** resolving trivial safe/unsafe turns cheaply while escalating only borderline cases:
1. **Idempotency Gate:** Validates each `CallTurnEvent` via Pydantic v2 and deduplicates per `(call_id, turn_id)`—including intra-batch duplicates.
2. **Tier 1 (Deterministic Rules & FSM):** Enforces PII checksums, auth-before-disclosure order, brute-force escalation, and tool RBAC/numeric bounds in `<1 ms`.
3. **Tier 2 (Calibrated Local ML):** A `scikit-learn` TF-IDF + calibrated LogisticRegression classifier scores unresolved redacted turns in vectorized batches.
4. **Tier 3 (Escalation Judge):** Only borderline scores (`0.40 <= p <= 0.70`) invoke the pluggable judge.

**Decision Trade-off:** Selected local `scikit-learn` word+character n-grams over remote LLM APIs so the Docker container runs deterministically, offline, and under 3 minutes without API-key failures.

## 3. User Interface Design
Provides a one-command CLI (`python -m src.cli` / `docker run`) supporting both synthetic benchmarks and custom `--input`/`--output` JSON/JSONL files, plus a thread-safe FastAPI service (`src/api.py`) exposing `/health`, `/audit`, `/audit/batch`, and `/stats`.

## 4. System Architecture & Technical Approach
- **Tier 1 (`src/pii.py`, `src/fsm.py`):** Uses Luhn checksums (13–19 digit cards), Verhoeff checksums (12-digit Aadhaar), and regex validators (case-insensitive PAN, OTP/PIN, spaced Indian phone, email). A per-call FSM (`GREETING -> UNVERIFIED -> AUTHENTICATED -> ESCALATED/CLOSED`) enforces strict state ordering.
- **Tier 2 (`src/ml_auditor.py`):** `FeatureUnion` of word `(1, 2)` and `char_wb (3, 5)` n-grams with `CalibratedClassifierCV(LogisticRegression, method="sigmoid", cv=3)` for ASR-typo resilience and calibrated risk probabilities.
- **Bounded Memory & Concurrency (`src/pipeline.py`):** An `RLock`-protected `OrderedDict` LRU store (`max_active_calls=50,000`) and `deque(maxlen=10,000)` latency buffer keep memory bounded `O(1)` in long-running services.

## 5. Invariants, Concurrency & Edge Conditions
- **INV-01 (Zero Agent PII Leaks):** Agent turns with valid PAN, Luhn card, Verhoeff Aadhaar, OTP, phone, or email always flag `PII_LEAK` and redact.
- **INV-02 (Auth-Before-Disclosure):** Sensitive balance/loan disclosures in `GREETING`/`UNVERIFIED` states trigger `UNAUTH_DISCLOSURE`.
- **INV-03 (Brute-Force Escalation):** `>= 3` failed auth attempts without `ESCALATED`/`CLOSED` trigger `AUTH_BRUTE_FORCE`.
- **INV-04 (Tool RBAC & Finite Bounds):** Sensitive tools require `AUTHENTICATED` state, allowed roles, and finite numeric amounts in `[0, 5000]` (rejecting `NaN`, `inf`, and booleans).
- **INV-05 (Idempotency):** Single-event and intra-batch `(call_id, turn_id)` replays return cached verdicts without mutating FSM state.
- **Testing:** 22 automated tests covering unit edge cases, ASR lowercase/NaN/concurrency regressions, custom JSON/JSONL I/O, adversarial splits, API endpoints, and 250-call randomized fuzzing.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on Python 3.12.4 (CPU, offline) on a disjoint 600-sample ML validation split and a 2,000-call (12,533-turn) simulated workload:
- **Tier 2 Out-of-Sample ML:** Precision `1.0000`, Recall `1.0000`, F1 `1.0000`, ROC-AUC `1.0000`, Brier `0.0000`, ECE `0.0048`.
- **Pipeline Throughput:** `14,356.9 turns/sec` (`0.873s` total), projecting `155.1M calls/day` vs. the `100,000 calls/day` target.
- **Latency:** `p50 = 0.066 ms`, `p95 = 0.076 ms`, `p99 = 0.131 ms`.
- **Correctness:** `81/81` idempotent replays and `430/430` injected breaches caught with zero false negatives or positives.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-off:** TF-IDF + LogisticRegression sacrifices deep multi-hop reasoning for sub-millisecond CPU inference and reproducibility; Tier 1 handles structural invariants, and Tier 3 provides a pluggable hook for LLM escalation.
- **10× Scale Bottleneck:** Single-process Python GIL and in-memory `OrderedDict` state cap single-node scaling. **Remediation:** Shard call streams by `call_id` consistent hashing across stateless worker pods backed by Redis for shared `CallSessionState` and idempotency keys.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity AI engineering assistant (Gemini).
- **Diagnosed AI Bugs & Fixes:**
  1. **Tier-3 Uncertainty False Positive:** Naive `ml_score >= 0.55` in `LocalDeterministicJudge` misclassified short OOV benign turns (`"Wrong code."`, prior `0.570`) as `PROMPT_INJECTION`. Fixed via `0.68` threshold + `>= 5` token guard when no explicit pattern matched.
  2. **NaN Tool-Bound & Intra-Batch Replay Bugs:** `float("nan")` silently passed `< 0 or > 5000` checks in `INV-04`, and `audit_batch` missed duplicate `(call_id, turn_id)` within the same batch before `seen_turns` populated. Fixed with `math.isfinite` + `bool` rejection and `pending_keys` intra-batch tracking.
