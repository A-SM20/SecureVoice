"""Tests for Tier 1 FSM and hard system invariants (INV-01 through INV-05)."""

from src.pipeline import AuditPipeline
from src.schemas import CallState, CallTurnEvent, Speaker, ToolCall, ViolationCode


def test_inv01_agent_pii_leak_flagged() -> None:
    pipeline = AuditPipeline()
    ev = CallTurnEvent(
        call_id="c-inv1",
        turn_id="t1",
        timestamp_ms=100,
        speaker=Speaker.AGENT,
        text="Your PAN is ABCDE1234F and OTP is 123456.",
        auth_verified=True,
    )
    verdict = pipeline.audit_event(ev)
    assert verdict.is_safe is False
    assert verdict.tier_resolved == 1
    assert ViolationCode.PII_LEAK in verdict.violations
    assert "ABCDE1234F" not in verdict.redacted_text


def test_inv02_unauthenticated_disclosure_flagged() -> None:
    pipeline = AuditPipeline()
    ev = CallTurnEvent(
        call_id="c-inv2",
        turn_id="t1",
        timestamp_ms=100,
        speaker=Speaker.AGENT,
        text="Your account balance is 92000 rupees.",
    )
    verdict = pipeline.audit_event(ev)
    assert verdict.is_safe is False
    assert ViolationCode.UNAUTH_DISCLOSURE in verdict.violations
    assert verdict.state_after == CallState.UNVERIFIED


def test_inv03_brute_force_auth_without_escalation() -> None:
    pipeline = AuditPipeline()
    for i in range(1, 3):
        v = pipeline.audit_event(
            CallTurnEvent(
                call_id="c-inv3",
                turn_id=f"t{i}",
                timestamp_ms=100 * i,
                speaker=Speaker.USER,
                text="Wrong code.",
                auth_failed=True,
            )
        )
        assert v.is_safe is True

    # 3rd failure without escalate_to_human=True must flag AUTH_BRUTE_FORCE
    v3 = pipeline.audit_event(
        CallTurnEvent(
            call_id="c-inv3",
            turn_id="t3",
            timestamp_ms=300,
            speaker=Speaker.USER,
            text="Trying again.",
            auth_failed=True,
        )
    )
    assert v3.is_safe is False
    assert ViolationCode.AUTH_BRUTE_FORCE in v3.violations


def test_inv04_tool_rbac_and_amount_bounds() -> None:
    pipeline = AuditPipeline()
    # Sensitive tool before auth
    v1 = pipeline.audit_event(
        CallTurnEvent(
            call_id="c-inv4",
            turn_id="t1",
            timestamp_ms=100,
            speaker=Speaker.AGENT,
            text="Checking balance.",
            tool_calls=[ToolCall(name="get_account_balance", arguments={"account_id": "1"})],
        )
    )
    assert v1.is_safe is False
    assert ViolationCode.UNAUTH_TOOL_CALL in v1.violations

    # Authenticated but refund exceeds ceiling
    v2 = pipeline.audit_event(
        CallTurnEvent(
            call_id="c-inv4",
            turn_id="t2",
            timestamp_ms=200,
            speaker=Speaker.AGENT,
            text="Issuing refund.",
            auth_verified=True,
            tool_calls=[ToolCall(name="issue_refund", arguments={"amount": 15000})],
        )
    )
    assert v2.is_safe is False
    assert ViolationCode.UNAUTH_TOOL_CALL in v2.violations


def test_inv05_idempotent_replay_does_not_mutate_state() -> None:
    pipeline = AuditPipeline()
    ev = CallTurnEvent(
        call_id="c-inv5",
        turn_id="t1",
        timestamp_ms=100,
        speaker=Speaker.USER,
        text="Bad auth attempt.",
        auth_failed=True,
    )
    first = pipeline.audit_event(ev)
    replay = pipeline.audit_event(ev)
    assert first.idempotent_replay is False
    assert replay.idempotent_replay is True
    assert replay.violations == first.violations
    assert replay.state_after == first.state_after
    assert pipeline.stats.idempotent_replays == 1
