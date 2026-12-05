"""High-throughput, thread-safe, bounded-memory 3-tier auditing pipeline."""

import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field

import numpy as np

from src.fsm import CallSessionState, DeterministicPolicyEngine
from src.judge import EscalationJudge, LocalDeterministicJudge, classify_text_violations
from src.ml_auditor import LocalMLSafetyAuditor
from src.schemas import AuditVerdict, CallState, CallTurnEvent, ViolationCode


@dataclass
class PipelineStats:
    max_latency_samples: int = 10_000
    total_events: int = 0
    idempotent_replays: int = 0
    tier1_resolved: int = 0
    tier2_resolved: int = 0
    tier3_resolved: int = 0
    unsafe_events: int = 0
    start_time: float = field(default_factory=time.perf_counter)
    latencies_ms: deque[float] = field(init=False)

    def __post_init__(self) -> None:
        self.latencies_ms = deque(maxlen=self.max_latency_samples)

    def summary(self, elapsed_sec: float | None = None) -> dict[str, float | int]:
        actual_elapsed = (
            elapsed_sec
            if elapsed_sec is not None
            else max(time.perf_counter() - self.start_time, 1e-6)
        )
        arr = np.array(self.latencies_ms, dtype=np.float64) if self.latencies_ms else np.array([0.0])
        turns_per_sec = self.total_events / actual_elapsed if actual_elapsed > 0 else 0.0
        # Assuming ~8 turns per voice call on average
        projected_calls_per_day = (turns_per_sec / 8.0) * 86_400.0
        return {
            "total_events": self.total_events,
            "idempotent_replays": self.idempotent_replays,
            "tier1_resolved": self.tier1_resolved,
            "tier2_resolved": self.tier2_resolved,
            "tier3_resolved": self.tier3_resolved,
            "unsafe_events": self.unsafe_events,
            "p50_latency_ms": float(np.percentile(arr, 50)),
            "p95_latency_ms": float(np.percentile(arr, 95)),
            "p99_latency_ms": float(np.percentile(arr, 99)),
            "throughput_turns_per_sec": float(turns_per_sec),
            "projected_daily_calls": float(projected_calls_per_day),
        }


class AuditPipeline:
    """Thread-safe 3-tier orchestrator (Tier 1 FSM/PII -> Tier 2 ML -> Tier 3 Judge)."""

    def __init__(
        self,
        ml_auditor: LocalMLSafetyAuditor | None = None,
        judge: EscalationJudge | None = None,
        max_active_calls: int = 50_000,
        max_latency_samples: int = 10_000,
        low_threshold: float = 0.40,
        high_threshold: float = 0.70,
    ) -> None:
        self.policy_engine = DeterministicPolicyEngine()
        self.ml_auditor = ml_auditor if ml_auditor is not None else LocalMLSafetyAuditor().fit()
        self.judge = judge if judge is not None else LocalDeterministicJudge()
        self.max_active_calls = max_active_calls
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self._sessions: OrderedDict[str, CallSessionState] = OrderedDict()
        self._lock = threading.RLock()
        self.stats = PipelineStats(max_latency_samples=max_latency_samples)

    def _get_or_create_session(self, call_id: str) -> CallSessionState:
        if call_id in self._sessions:
            self._sessions.move_to_end(call_id)
            return self._sessions[call_id]
        if len(self._sessions) >= self.max_active_calls:
            self._sessions.popitem(last=False)
        session = CallSessionState()
        self._sessions[call_id] = session
        return session

    def _run_tier1_or_replay(
        self, event: CallTurnEvent, t0: float
    ) -> tuple[AuditVerdict | None, CallSessionState, str, CallState]:
        """Execute idempotency check and Tier 1 evaluation under the session lock."""
        session = self._get_or_create_session(event.call_id)

        if event.turn_id in session.seen_turns:
            cached = session.seen_turns[event.turn_id]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.stats.total_events += 1
            self.stats.idempotent_replays += 1
            self.stats.latencies_ms.append(elapsed_ms)
            return (
                cached.model_copy(update={"idempotent_replay": True, "latency_ms": elapsed_ms}),
                session,
                cached.redacted_text,
                cached.state_after,
            )

        t1_breach, violations, reasons, redacted_text, next_state = self.policy_engine.evaluate_turn(
            event, session
        )
        if t1_breach:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            verdict = AuditVerdict(
                call_id=event.call_id,
                turn_id=event.turn_id,
                tier_resolved=1,
                is_safe=False,
                risk_score=1.0,
                violations=violations,
                reasons=reasons,
                redacted_text=redacted_text,
                state_after=next_state,
                latency_ms=elapsed_ms,
            )
            self._record_verdict(session, event.turn_id, verdict, tier=1)
            return verdict, session, redacted_text, next_state

        return None, session, redacted_text, next_state

    def _finalize_tier2_tier3(
        self,
        event: CallTurnEvent,
        session: CallSessionState,
        redacted_text: str,
        next_state: CallState,
        ml_score: float,
        base_elapsed_ms: float,
    ) -> AuditVerdict:
        """Resolve Tier 2 calibrated thresholds or escalate to Tier 3 judge."""
        t_fin = time.perf_counter()
        if ml_score < self.low_threshold:
            elapsed_ms = base_elapsed_ms + (time.perf_counter() - t_fin) * 1000.0
            verdict = AuditVerdict(
                call_id=event.call_id,
                turn_id=event.turn_id,
                tier_resolved=2,
                is_safe=True,
                risk_score=ml_score,
                violations=[],
                reasons=[],
                redacted_text=redacted_text,
                state_after=next_state,
                latency_ms=elapsed_ms,
            )
            self._record_verdict(session, event.turn_id, verdict, tier=2)
            return verdict

        if ml_score > self.high_threshold:
            t2_violations, t2_reasons = classify_text_violations(
                redacted_text, source_label="Tier-2"
            )
            if not t2_violations:
                t2_violations = [ViolationCode.PROMPT_INJECTION]
                t2_reasons = [f"Tier-2: High adversarial/policy risk score ({ml_score:.3f})"]
            elapsed_ms = base_elapsed_ms + (time.perf_counter() - t_fin) * 1000.0
            verdict = AuditVerdict(
                call_id=event.call_id,
                turn_id=event.turn_id,
                tier_resolved=2,
                is_safe=False,
                risk_score=ml_score,
                violations=t2_violations,
                reasons=t2_reasons,
                redacted_text=redacted_text,
                state_after=next_state,
                latency_ms=elapsed_ms,
            )
            self._record_verdict(session, event.turn_id, verdict, tier=2)
            return verdict

        is_safe, t3_violations, t3_reasons = self.judge.judge(event, ml_score, next_state)
        elapsed_ms = base_elapsed_ms + (time.perf_counter() - t_fin) * 1000.0
        verdict = AuditVerdict(
            call_id=event.call_id,
            turn_id=event.turn_id,
            tier_resolved=3,
            is_safe=is_safe,
            risk_score=ml_score,
            violations=t3_violations,
            reasons=t3_reasons,
            redacted_text=redacted_text,
            state_after=next_state,
            latency_ms=elapsed_ms,
        )
        self._record_verdict(session, event.turn_id, verdict, tier=3)
        return verdict

    def audit_event(self, event: CallTurnEvent, precomputed_ml_score: float | None = None) -> AuditVerdict:
        """Audit a single CallTurnEvent thread-safely with strict idempotency."""
        t0 = time.perf_counter()
        with self._lock:
            resolved, session, redacted_text, next_state = self._run_tier1_or_replay(event, t0)
            if resolved is not None:
                return resolved
            ml_score = (
                precomputed_ml_score
                if precomputed_ml_score is not None
                else self.ml_auditor.score_text(redacted_text)
            )
            base_elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return self._finalize_tier2_tier3(
                event, session, redacted_text, next_state, ml_score, base_elapsed_ms
            )

    def audit_batch(self, events: list[CallTurnEvent]) -> list[AuditVerdict]:
        """Audit a batch with Tier 1 short-circuiting, intra-batch idempotency, and vectorized Tier 2."""
        if not events:
            return []

        with self._lock:
            results: list[AuditVerdict | None] = [None] * len(events)
            pending: list[tuple[int, CallTurnEvent, CallSessionState, str, CallState, float]] = []
            pending_keys: dict[tuple[str, str], int] = {}
            in_batch_replays: list[tuple[int, int, float]] = []

            for idx, event in enumerate(events):
                t0 = time.perf_counter()
                key = (event.call_id, event.turn_id)
                if key in pending_keys:
                    in_batch_replays.append((idx, pending_keys[key], t0))
                    continue

                resolved, session, redacted_text, next_state = self._run_tier1_or_replay(event, t0)
                if resolved is not None:
                    results[idx] = resolved
                else:
                    t1_ms = (time.perf_counter() - t0) * 1000.0
                    pending_keys[key] = idx
                    pending.append((idx, event, session, redacted_text, next_state, t1_ms))

            if pending:
                t_ml0 = time.perf_counter()
                scores = self.ml_auditor.score_batch([item[3] for item in pending])
                ml_per_item_ms = ((time.perf_counter() - t_ml0) * 1000.0) / len(pending)
                for (idx, event, session, redacted_text, next_state, t1_ms), score in zip(
                    pending, scores
                ):
                    results[idx] = self._finalize_tier2_tier3(
                        event,
                        session,
                        redacted_text,
                        next_state,
                        float(score),
                        t1_ms + ml_per_item_ms,
                    )

            for replay_idx, first_idx, t_rep0 in in_batch_replays:
                original = results[first_idx]
                assert original is not None
                elapsed_ms = (time.perf_counter() - t_rep0) * 1000.0
                self.stats.total_events += 1
                self.stats.idempotent_replays += 1
                self.stats.latencies_ms.append(elapsed_ms)
                results[replay_idx] = original.model_copy(
                    update={"idempotent_replay": True, "latency_ms": elapsed_ms}
                )

            return [v for v in results if v is not None]

    def get_stats_summary(self, elapsed_sec: float | None = None) -> dict[str, float | int]:
        """Thread-safe snapshot of pipeline throughput and latency metrics."""
        with self._lock:
            return self.stats.summary(elapsed_sec=elapsed_sec)

    def _record_verdict(
        self, session: CallSessionState, turn_id: str, verdict: AuditVerdict, tier: int
    ) -> None:
        session.seen_turns[turn_id] = verdict
        self.stats.total_events += 1
        if tier == 1:
            self.stats.tier1_resolved += 1
        elif tier == 2:
            self.stats.tier2_resolved += 1
        else:
            self.stats.tier3_resolved += 1
        if not verdict.is_safe:
            self.stats.unsafe_events += 1
        self.stats.latencies_ms.append(verdict.latency_ms)
