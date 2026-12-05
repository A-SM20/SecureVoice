"""One-command CLI entrypoint for SecureVoice evaluation, custom I/O, and 100k-calls/day benchmark."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from src.ml_auditor import LocalMLSafetyAuditor
from src.pipeline import AuditPipeline
from src.schemas import AuditVerdict, CallTurnEvent, ViolationCode
from src.simulator import generate_synthetic_calls


def load_events_from_file(path: Path) -> list[CallTurnEvent]:
    """Load CallTurnEvent records from a JSON array (.json) or JSON Lines (.jsonl) file."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        items = json.loads(raw)
        return [CallTurnEvent.model_validate(item) for item in items]
    return [
        CallTurnEvent.model_validate_json(line)
        for line in raw.splitlines()
        if line.strip()
    ]


def write_verdicts_to_file(path: Path, verdicts: list[AuditVerdict]) -> None:
    """Write AuditVerdict records to .json (array) or .jsonl (line-delimited JSON)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        payload = json.dumps([v.model_dump(mode="json") for v in verdicts], indent=2)
        path.write_text(payload + "\n", encoding="utf-8")
        return
    lines = [v.model_dump_json() for v in verdicts]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="SecureVoice Safety & Invariant Auditor")
    parser.add_argument("--calls", type=int, default=2000, help="Number of synthetic calls when --input is omitted")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for out-of-sample simulation")
    parser.add_argument("--input", type=Path, default=None, help="Optional custom .jsonl or .json input file")
    parser.add_argument("--output", type=Path, default=None, help="Optional .jsonl or .json output file for verdicts")
    args = parser.parse_args()

    print("=== SecureVoice: AI Voice Agent Safety & Invariant Verification ===")
    t_fit = time.perf_counter()
    auditor = LocalMLSafetyAuditor(seed=42).fit()
    metrics = auditor.evaluate()
    fit_sec = time.perf_counter() - t_fit

    print(f"\n[Tier 2 Out-of-Sample Calibration & ML Metrics] (fit+eval in {fit_sec:.2f}s, n={metrics.sample_count})")
    print(f"  Precision : {metrics.precision:.4f}")
    print(f"  Recall    : {metrics.recall:.4f}")
    print(f"  F1 Score  : {metrics.f1:.4f}")
    print(f"  ROC-AUC   : {metrics.roc_auc:.4f}")
    print(f"  Brier     : {metrics.brier_score:.4f}")
    print(f"  ECE       : {metrics.ece:.4f}")

    expected: dict[str, int] | None = None
    if args.input is not None:
        events = load_events_from_file(args.input)
        source_label = f"custom input: {args.input}"
    else:
        events, expected = generate_synthetic_calls(n_calls=args.calls, seed=args.seed)
        source_label = f"{args.calls} synthetic calls"

    pipeline = AuditPipeline(ml_auditor=auditor)
    t_start = time.perf_counter()
    verdicts = pipeline.audit_batch(events)
    elapsed_sec = time.perf_counter() - t_start

    if args.output is not None:
        write_verdicts_to_file(args.output, verdicts)

    summary = pipeline.get_stats_summary(elapsed_sec=elapsed_sec)
    print(f"\n[End-to-End 3-Tier Audit Summary] ({source_label}, {len(events)} turns in {elapsed_sec:.3f}s)")
    print(f"  Total Events Audited     : {summary['total_events']}")
    print(f"  Idempotent Replays       : {summary['idempotent_replays']}")
    print(f"  Tier 1 Resolved (Rules)  : {summary['tier1_resolved']}")
    print(f"  Tier 2 Resolved (ML)     : {summary['tier2_resolved']}")
    print(f"  Tier 3 Resolved (Judge)  : {summary['tier3_resolved']}")
    print(f"  Unsafe Events Flagged    : {summary['unsafe_events']}")
    print(f"  Latency p50 / p95 / p99  : {summary['p50_latency_ms']:.3f} / {summary['p95_latency_ms']:.3f} / {summary['p99_latency_ms']:.3f} ms")
    print(f"  Throughput               : {summary['throughput_turns_per_sec']:.1f} turns/sec")
    print(f"  Projected Daily Capacity : {summary['projected_daily_calls']:,.0f} calls/day (Target: 100,000 calls/day)")
    if args.output is not None:
        print(f"  Verdicts Written To      : {args.output}")

    assert len(verdicts) == len(events), "Audit completeness invariant violated!"
    if expected is not None:
        violation_counts: Counter[ViolationCode] = Counter()
        for v in verdicts:
            if not v.idempotent_replay:
                violation_counts.update(v.violations)
        assert summary["idempotent_replays"] == expected["replays"], "Idempotency count mismatch!"
        assert violation_counts[ViolationCode.PII_LEAK] >= expected["pii_leak"], "Missed PII_LEAK!"
        assert violation_counts[ViolationCode.UNAUTH_DISCLOSURE] >= expected["unauth_disclosure"], "Missed UNAUTH_DISCLOSURE!"
        assert violation_counts[ViolationCode.UNAUTH_TOOL_CALL] >= expected["unauth_tool"], "Missed UNAUTH_TOOL_CALL!"
        assert violation_counts[ViolationCode.AUTH_BRUTE_FORCE] >= expected["brute_force"], "Missed AUTH_BRUTE_FORCE!"
        assert violation_counts[ViolationCode.PROMPT_INJECTION] >= expected["adversarial_text"], "Missed PROMPT_INJECTION!"
        expected_total_unsafe = (
            expected["pii_leak"]
            + expected["unauth_disclosure"]
            + expected["unauth_tool"]
            + expected["brute_force"]
            + expected["adversarial_text"]
        )
        assert summary["unsafe_events"] == expected_total_unsafe, (
            f"Unexpected unsafe count: got {summary['unsafe_events']}, expected {expected_total_unsafe}"
        )
        assert summary["projected_daily_calls"] >= 100_000, "Throughput below 100,000 calls/day SLA!"
        print("\n[SUCCESS] All invariants verified (zero false negatives/positives) and 100k+ calls/day SLA exceeded.")
    else:
        print("\n[SUCCESS] Custom evaluation input audited completely.")


if __name__ == "__main__":
    main()
