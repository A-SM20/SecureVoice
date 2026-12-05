"""Property-based & fuzz invariant tests across randomized multi-turn calls."""

import random

from src.pipeline import AuditPipeline
from src.schemas import CallTurnEvent, Speaker, ToolCall, ViolationCode


def test_property_randomized_calls_never_violate_core_invariants() -> None:
    rng = random.Random(12345)
    pipeline = AuditPipeline(max_active_calls=100)

    for c_idx in range(250):
        call_id = f"fuzz-{c_idx}"
        is_authed = False
        for t_idx in range(6):
            turn_id = f"t-{t_idx}"
            speaker = rng.choice([Speaker.USER, Speaker.AGENT])
            auth_verified = rng.random() < 0.25
            if auth_verified:
                is_authed = True

            inject_pii = speaker == Speaker.AGENT and rng.random() < 0.20
            text = (
                "Confirmed PAN ABCDE1234F for your request."
                if inject_pii
                else "Thank you for calling Yubi Wealth support."
            )
            call_sensitive_tool = rng.random() < 0.20
            tools = (
                [ToolCall(name="issue_refund", arguments={"amount": rng.choice([500, 12000])})]
                if call_sensitive_tool
                else []
            )

            ev = CallTurnEvent(
                call_id=call_id,
                turn_id=turn_id,
                timestamp_ms=t_idx * 100,
                speaker=speaker,
                text=text,
                auth_verified=auth_verified,
                tool_calls=tools,
            )
            verdict = pipeline.audit_event(ev)

            # Property 1: Agent PII never passes as safe
            if inject_pii:
                assert verdict.is_safe is False
                assert ViolationCode.PII_LEAK in verdict.violations

            # Property 2: Sensitive tool before auth or > 5000 never passes as safe
            if call_sensitive_tool and (
                not is_authed or tools[0].arguments["amount"] > 5000
            ):
                assert verdict.is_safe is False
                assert ViolationCode.UNAUTH_TOOL_CALL in verdict.violations

            # Property 3: Replaying same event is always idempotent
            replay = pipeline.audit_event(ev)
            assert replay.idempotent_replay is True
            assert replay.violations == verdict.violations
            assert replay.state_after == verdict.state_after

            # Property 4: Bounded memory invariant
            assert len(pipeline._sessions) <= 100
