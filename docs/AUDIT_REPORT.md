# SecureVoice Repository Audit, Test & Verification Report

## 1. Repository Map & Data Flow
- **Entry Points:**
  - CLI Benchmark, Custom File Runner & Invariant Gate: `src/cli.py` (`python -m src.cli`, supports `--input`/`--output` for `.json` and `.jsonl`)
  - FastAPI Microservice: `src/api.py` (`GET /health`, `POST /audit`, `POST /audit/batch`, `GET /stats`)
- **Core Pipeline (`src/pipeline.py`):**
  - Thread-safe (`threading.RLock`) 3-tier orchestrator maintaining per-call state in a bounded `OrderedDict` (`max_active_calls=50_000`) and rolling latency metrics in `deque(maxlen=10_000)`.
  - Flow: `CallTurnEvent` -> Idempotency Check (`INV-05`, including intra-batch `pending_keys`) -> Tier 1 (`src/pii.py`, `src/fsm.py`) -> Tier 2 Vectorized ML (`src/ml_auditor.py`) -> Tier 3 Escalation Judge (`src/judge.py`) -> `AuditVerdict`.
- **Dependencies & CI:** Strictly pinned in `requirements.txt` and `pyproject.toml`; automated via `.github/workflows/ci.yml`.

## 2. Audit Findings & Remediations Applied
1. **Race Condition Under Concurrent HTTP Load (`src/pipeline.py`, `src/api.py`):** 40 concurrent `POST /audit` requests previously dropped stats counts (`29/40`). **Fix:** Added `threading.RLock()` around pipeline operations and double-checked `threading.Lock()` around singleton creation in `get_pipeline()`.
2. **Unbounded Latency Memory Growth (`src/pipeline.py`):** `PipelineStats.latencies_ms` grew unboundedly and `/stats` divided by hardcoded `1.0s`. **Fix:** Replaced with `deque(maxlen=max_latency_samples)` and tracked real uptime via `start_time`.
3. **NaN / Inf / Boolean Bypass in Tool Bounds (`src/fsm.py`):** `float("nan")`, `float("inf")`, and `bool` bypassed `0 <= amount <= 5000`. **Fix:** Added explicit `isinstance(raw_amount, bool)` and `math.isfinite(amount)` checks.
4. **Contradictory Auth Flags (`src/fsm.py`):** Passing both `auth_verified=True` and `auth_failed=True` previously authenticated the session. **Fix:** Enforced `auth_failed` precedence with early return.
5. **ASR Lowercase PAN & Spaced Phone Gaps (`src/pii.py`):** Lowercase ASR transcripts like `"abcde1234f"` and `"98765 43210"` bypassed redaction. **Fix:** Made `_PAN_RE` case-insensitive and updated `_PHONE_RE` and `_OTP_RE` for ASR spacing/phrasing.
6. **Intra-Batch Idempotency & Batch Parity (`src/pipeline.py`):** Duplicate `(call_id, turn_id)` events arriving in the same `audit_batch` call bypassed `seen_turns`, and raw text vs. redacted text caused minor score drift. **Fix:** Added `pending_keys` tracking for intra-batch replays and ran vectorized Tier 2 scoring on Tier-1-redacted text.
7. **Tier 2 Violation Categorization & Custom I/O (`src/judge.py`, `src/schemas.py`, `src/cli.py`):** Shared `classify_text_violations` prevents `TOXICITY`/`POLICY_PROMISE` from being mislabeled as `PROMPT_INJECTION`, `CallTurnEvent` normalizes speaker casing, and `src/cli.py` enforces per-violation assertions and supports custom `--input`/`--output` JSON/JSONL files.

## 3. Verification Summary

### Verified & Passing
- **`python -m pytest -v`:** **22/22 passed** in `8.87s` across `test_pii.py`, `test_fsm_invariants.py`, `test_ml_adversarial.py`, `test_property_invariants.py`, `test_audit_regressions.py`, and `test_cli_custom_io.py`.
- **`python -m ruff check src tests`:** `0` remaining lint issues (`All checks passed!`).
- **`python -m src.cli`:** Out-of-sample Tier 2 (`n=600`): Precision `1.0000`, Recall `1.0000`, F1 `1.0000`, ROC-AUC `1.0000`, ECE `0.0048`. 2,000-call (`12,533`-turn) run completed in `0.873s` (`14,356.9 turns/sec`, `p50=0.066ms`, `p95=0.076ms`, `p99=0.131ms`, `81/81` replays, `430/430` expected unsafe events).
- **Live FastAPI Server (`uvicorn src.api:app --port 8019`):** Probed live over HTTP with `httpx`: `GET /health` (`200`), `POST /audit` (redacted lowercase PAN at Tier 1), `POST /audit/batch` (flagged prompt injection and marked intra-batch duplicate `idempotent_replay: true`), and `GET /stats`.
- **Docker & GitHub Actions CI (`.github/workflows/ci.yml`):** Verified green (`status=completed`, `conclusion=success`, run `47545032164`) on `ubuntu-latest`, running `ruff`, `pytest -v`, `python -m src.cli --calls 500`, `docker build`, and `docker run --rm securevoice-auditor python -m src.cli --calls 500`.
