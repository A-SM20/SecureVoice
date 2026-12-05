# SecureVoice Repository Audit, Test & Verification Report

## 1. Repository Map & Data Flow
- **Entry Points:**
  - CLI Benchmark & Invariant Gate: `src/cli.py` (`python -m src.cli`)
  - FastAPI Microservice: `src/api.py` (`GET /health`, `POST /audit`, `POST /audit/batch`, `GET /stats`)
- **Core Pipeline (`src/pipeline.py`):**
  - Thread-safe (`threading.RLock`) 3-tier orchestrator maintaining per-call state in a bounded `OrderedDict` (`max_active_calls=50_000`) and rolling latency metrics in `deque(maxlen=10_000)`.
  - Flow: `CallTurnEvent` -> Idempotency Check (`INV-05`) -> Tier 1 (`src/pii.py`, `src/fsm.py`) -> Tier 2 Vectorized ML (`src/ml_auditor.py`) -> Tier 3 Escalation Judge (`src/judge.py`) -> `AuditVerdict`.
- **Dependencies (`requirements.txt`, `pyproject.toml`):** Strictly pinned (`pydantic==2.10.6`, `numpy==2.1.3`, `scikit-learn==1.8.0`, `fastapi==0.115.11`, `uvicorn==0.34.0`, `pytest==8.4.2`, `httpx==0.28.1`). No database or external network services required.

## 2. Audit Findings & Remediations Applied
1. **Race Condition Under Concurrent HTTP Load (`src/pipeline.py`, `src/api.py`):** 40 concurrent `POST /audit` requests previously dropped stats counts (`29/40`). **Fix:** Added `threading.RLock()` around pipeline operations and double-checked `threading.Lock()` around singleton creation in `get_pipeline()`.
2. **Unbounded Latency Memory Growth (`src/pipeline.py`):** `PipelineStats.latencies_ms` grew unboundedly and `/stats` divided by hardcoded `1.0s`. **Fix:** Replaced with `deque(maxlen=max_latency_samples)` and tracked real uptime via `start_time`.
3. **NaN / Inf / Boolean Bypass in Tool Bounds (`src/fsm.py`):** `float("nan")`, `float("inf")`, and `bool` bypassed `0 <= amount <= 5000`. **Fix:** Added explicit `isinstance(raw_amount, bool)` and `math.isfinite(amount)` checks.
4. **Contradictory Auth Flags (`src/fsm.py`):** Passing both `auth_verified=True` and `auth_failed=True` previously authenticated the session. **Fix:** Enforced `auth_failed` precedence with early return.
5. **ASR Lowercase PAN & Spaced Phone Gaps (`src/pii.py`):** Lowercase ASR transcripts like `"abcde1234f"` and `"98765 43210"` bypassed redaction. **Fix:** Made `_PAN_RE` case-insensitive and updated `_PHONE_RE` and `_OTP_RE` for ASR spacing/phrasing.
6. **Intra-Batch Idempotency & Batch Parity (`src/pipeline.py`):** Duplicate `(call_id, turn_id)` events arriving in the same `audit_batch` call bypassed `seen_turns`, and raw text vs. redacted text caused minor score drift. **Fix:** Added `pending_keys` tracking for intra-batch replays and ran vectorized Tier 2 scoring on Tier-1-redacted text.
7. **Tier 2 Violation Categorization & CLI Assertions (`src/judge.py`, `src/pipeline.py`, `src/cli.py`):** Shared `classify_text_violations` helper prevents `TOXICITY` / `POLICY_PROMISE` from being mislabeled as `PROMPT_INJECTION`, and `src/cli.py` now enforces per-violation zero-false-negative/positive assertions.

## 3. Verification Summary

### Verified & Passing
- **`python -m pytest -v`:** **19/19 passed** in `7.47s` across `test_pii.py`, `test_fsm_invariants.py`, `test_ml_adversarial.py`, `test_property_invariants.py`, and `test_audit_regressions.py`.
- **`python -m ruff check src tests`:** `0` remaining lint issues (`All checks passed!`).
- **`python -m src.cli`:** Out-of-sample Tier 2 (`n=600`): Precision `1.0000`, Recall `1.0000`, F1 `1.0000`, ROC-AUC `1.0000`, ECE `0.0048`. 2,000-call (`12,533`-turn) run completed in `0.735s` (`17,045.8 turns/sec`, `p50=0.056ms`, `p95=0.064ms`, `p99=0.081ms`, `81/81` replays, `430/430` expected unsafe events).
- **Live FastAPI Server (`uvicorn src.api:app --port 8019`):** Probed live over HTTP with `httpx`: `GET /health` returned `200`, `POST /audit` flagged & redacted lowercase PAN at Tier 1, `POST /audit/batch` flagged prompt injection and marked the intra-batch duplicate `idempotent_replay: true`, and `GET /stats` reported exact counts.

### Unverified (Environment Constraint)
- **Docker Container Build & Execution (`docker build` / `docker run`):** Could not be executed because the host **Docker Desktop Linux Engine daemon** (`//./pipe/dockerDesktopLinuxEngine`) is not running. Verified via `docker info` (both sandboxed and unsandboxed). Start Docker Desktop and run `docker build -t securevoice-auditor . && docker run --rm securevoice-auditor` before final submission.
