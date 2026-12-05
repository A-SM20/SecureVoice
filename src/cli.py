"""One-command CLI entrypoint for SecureVoice evaluation and 100k-calls/day benchmark."""

import argparse
import time
from collections import Counter

from src.ml_auditor import LocalMLSafetyAuditor
from src.pipeline import AuditPipeline
from src.schemas import ViolationCode
from src.simulator import generate_synthetic_calls


def main() -> None:
    parser = argparse.ArgumentParser(description="SecureVoice Safety & Invariant Auditor")
    parser.add_argument("--calls", type=int, default=2000, help="Number of synthetic calls to audit")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for out-of-sample simulation")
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

    events, expected = generate_synthetic_calls(n_calls=args.calls, seed=args.seed)
    pipeline = AuditPipeline(ml_auditor=auditor)

    t_start = time.perf_counter()
    verdicts = pipeline.audit_batch(events)
    elapsed_sec = time.perf_counter() - t_start

    violation_counts: Counter[ViolationCode] = Counter()
    for v in verdicts:
        if not v.idempotent_replay:
            violation_counts.update(v.violations)

    summary = pipeline.get_stats_summary(elapsed_sec=elapsed_sec)
    print(f"\n[End-to-End 3-Tier Audit Benchmark] ({args.calls} calls, {len(events)} turns in {elapsed_sec:.3f}s)")
    print(f"  Total Events Audited     : {summary['total_events']}")
    print(f"  Idempotent Replays       : {summary['idempotent_replays']} (expected: {expected['replays']})")
    print(f"  Tier 1 Resolved (Rules)  : {summary['tier1_resolved']}")
    print(f"  Tier 2 Resolved (ML)     : {summary['tier2_resolved']}")
    print(f"  Tier 3 Resolved (Judge)  : {summary['tier3_resolved']}")
    print(f"  Unsafe Events Flagged    : {summary['unsafe_events']}")
    print(f"  Latency p50 / p95 / p99  : {summary['p50_latency_ms']:.3f} / {summary['p95_latency_ms']:.3f} / {summary['p99_latency_ms']:.3f} ms")
    print(f"  Throughput               : {summary['throughput_turns_per_sec']:.1f} turns/sec")
    print(f"  Projected Daily Capacity : {summary['projected_daily_calls']:,.0f} calls/day (Target: 100,000 calls/day)")

    assert len(verdicts) == len(events), "Audit completeness invariant violated!"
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


if __name__ == "__main__":
    main()
