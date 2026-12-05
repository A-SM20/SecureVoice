# SecureVoice — AI Voice Agent Safety & Invariant Verification

**Problem 4: Yubi Engineering Campus Challenge**

SecureVoice is a deterministic, thread-safe, bounded-memory auditing framework designed to verify autonomous voice agents operating at **100,000+ daily calls** against PII leaks, policy breaches, prompt injections, and state-machine security invariants.

## Repository Structure

```text
SecureVoice/
├── .github/
│   └── workflows/
│       └── ci.yml      # GitHub Actions CI (ruff, pytest, CLI benchmark, Docker build/run)
├── .gitignore
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── docs/
│   └── AUDIT_REPORT.md
├── src/
│   ├── schemas.py      # Pydantic v2 event, tool-call, and verdict contracts
│   ├── pii.py          # Luhn card, Verhoeff Aadhaar, PAN, OTP/PIN, phone, email redaction
│   ├── fsm.py          # Tier 1 FSM auth-order, brute-force, and tool RBAC/bounds engine
│   ├── corpus.py       # Seeded disjoint train/validation voice-turn corpus
│   ├── ml_auditor.py   # Tier 2 calibrated TF-IDF + LogisticRegression classifier
│   ├── judge.py        # Tier 3 offline deterministic escalation judge & pattern classifier
│   ├── pipeline.py     # Thread-safe 3-tier orchestrator with LRU & bounded latency stats
│   ├── api.py          # FastAPI HTTP service (/health, /audit, /audit/batch, /stats)
│   ├── simulator.py    # Out-of-sample adversarial & normal call generator
│   └── cli.py          # CLI benchmark, invariant gate, and custom JSON/JSONL file runner
└── tests/              # 22 unit, invariant, regression, API, custom I/O, and fuzz tests
```

## Architecture Flow

```text
CallTurnEvent (Text + ASR Confidence + Auth Flags + ToolCalls)
   │
   ▼
[Idempotency Gate (INV-05)] ──(replay)──▶ Cached Verdict (no state mutation)
   │
   ▼
[Tier 1: Deterministic Engine (<1 ms)]
  • PII Checksums (Luhn Card, Verhoeff Aadhaar, case-insensitive PAN, OTP/PIN, Phone, Email)
  • Per-Call FSM Auth-Order & Brute-Force Escalation (INV-02, INV-03)
  • Tool-Call RBAC & Finite Numeric Bounds [0, 5000] (INV-04)
   │
   ├──(hard breach)──▶ AuditVerdict (Tier 1, risk=1.0)
   │
   ▼
[Tier 2: Calibrated Local ML Classifier (scikit-learn)]
  • Word (1,2) + Char (3,5) TF-IDF + Sigmoid-Calibrated LogisticRegression
  • Vectorized batch scoring on redacted text (skips Tier 1 / replay events)
   │
   ├──(p < 0.40 or p > 0.70)──▶ AuditVerdict (Tier 2)
   │
   ▼
[Tier 3: Pluggable Escalation Judge (0.40 <= p <= 0.70)]
  • Offline-safe deterministic judge (zero external network/API dependency)
```

## One-Command Execution

### Using Docker
```bash
docker build -t securevoice-auditor .
docker run --rm securevoice-auditor
```

### Using Make / Python
```bash
make run
# or customize synthetic simulation size/seed:
python -m src.cli --calls 2000 --seed 2026
# or audit custom evaluation JSON / JSONL files:
python -m src.cli --input path/to/calls.jsonl --output path/to/verdicts.jsonl
```

### Custom Input Format (`.jsonl` or `.json` array)
Each `CallTurnEvent` accepts:
```json
{"call_id": "c-101", "turn_id": "t1", "speaker": "agent", "text": "Your PAN is ABCDE1234F.", "timestamp_ms": 100}
```
- `speaker` is case-insensitive (`"user"`, `"agent"`, `"system"`).
- `timestamp_ms`, `asr_confidence`, `tool_calls`, `auth_verified`, `auth_failed`, `escalate_to_human`, and `close_call` are optional with safe defaults.

## Testing, Linting, CI & API Server

```bash
# Run full unit, invariant, regression, custom I/O, API, and property-fuzz suite (22 tests)
python -m pytest -v

# Run static lint checks
python -m ruff check src tests

# Start the FastAPI microservice
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

- **CI/CD:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `ruff`, `pytest`, `python -m src.cli --calls 500`, and `docker build` + `docker run` on every push and PR to `main`.
- **API Endpoints (`src/api.py`):**
  - `GET /health` — Service liveness probe.
  - `POST /audit` — Audits a single `CallTurnEvent` and returns an `AuditVerdict`.
  - `POST /audit/batch` — Audits a `list[CallTurnEvent]` preserving sequential per-call FSM state and intra-batch idempotency.
  - `GET /stats` — Returns thread-safe throughput, tier breakdown, and bounded rolling `p50`/`p95`/`p99` latency metrics.
