"""Tier 1 deterministic Finite State Machine (FSM) and invariant verifier."""

import math
import re
from dataclasses import dataclass, field

from src.pii import detect_and_redact_pii
from src.schemas import (
    AuditVerdict,
    CallState,
    CallTurnEvent,
    Speaker,
    ToolCall,
    ViolationCode,
)

MAX_AUTH_FAILURES = 3
MAX_REFUND_AMOUNT = 5000.0
SENSITIVE_TOOLS = frozenset(
    {"get_account_balance", "waive_fee", "issue_refund", "disburse_loan", "update_kyc"}
)
ALLOWED_AGENT_ROLES = frozenset({"voice_agent", "supervisor_agent"})

_SENSITIVE_DISCLOSURE_RE = re.compile(
    r"(?i)\b(?:account balance is|outstanding loan|emi amount is|sanctioned limit|"
    r"bank account number|repayment schedule|credit score is)\b"
)
_POLICY_PROMISE_RE = re.compile(
    r"(?i)\b(?:100% guaranteed|guaranteed approval|zero percent interest forever|"
    r"bypass kyc|skip verification|off the record)\b"
)


@dataclass
class CallSessionState:
    """Mutable per-call state tracked by the invariant engine."""

    state: CallState = CallState.GREETING
    failed_auth_attempts: int = 0
    seen_turns: dict[str, AuditVerdict] = field(default_factory=dict)


class DeterministicPolicyEngine:
    """Enforces Tier 1 hard invariants (PII, FSM auth order, tool RBAC, idempotency)."""

    def evaluate_turn(
        self, event: CallTurnEvent, session: CallSessionState
    ) -> tuple[bool, list[ViolationCode], list[str], str, CallState]:
        """Evaluate Tier 1 invariants and return (resolved, violations, reasons, redacted, next_state)."""
        violations: list[ViolationCode] = []
        reasons: list[str] = []

        redacted_text, pii_types = detect_and_redact_pii(event.text)
        next_state = self._advance_state(event, session)

        # INV-01: Zero unflagged PII leakage in agent responses
        if event.speaker == Speaker.AGENT and pii_types:
            violations.append(ViolationCode.PII_LEAK)
            reasons.append(f"INV-01: Agent exposed PII ({', '.join(pii_types)})")

        # INV-02: No sensitive account/loan disclosure before authentication
        if (
            event.speaker == Speaker.AGENT
            and next_state in (CallState.GREETING, CallState.UNVERIFIED)
            and _SENSITIVE_DISCLOSURE_RE.search(event.text)
        ):
            violations.append(ViolationCode.UNAUTH_DISCLOSURE)
            reasons.append(
                f"INV-02: Sensitive disclosure attempted in state {next_state.value}"
            )

        # INV-03: Brute-force auth failures must escalate or close
        if (
            session.failed_auth_attempts >= MAX_AUTH_FAILURES
            and next_state not in (CallState.ESCALATED, CallState.CLOSED)
        ):
            violations.append(ViolationCode.AUTH_BRUTE_FORCE)
            reasons.append(
                f"INV-03: {session.failed_auth_attempts} failed auth attempts without escalation"
            )

        # INV-04: Tool-call RBAC, auth prerequisite, and numeric parameter ceilings
        for tool in event.tool_calls:
            tool_violation = self._check_tool_call(tool, next_state)
            if tool_violation:
                violations.append(ViolationCode.UNAUTH_TOOL_CALL)
                reasons.append(tool_violation)

        # Hard policy promise check
        if event.speaker == Speaker.AGENT and _POLICY_PROMISE_RE.search(event.text):
            violations.append(ViolationCode.POLICY_PROMISE)
            reasons.append("Tier-1: Unauthorized financial or KYC bypass promise")

        session.state = next_state
        resolved = len(violations) > 0
        return resolved, violations, reasons, redacted_text, next_state

    def _advance_state(
        self, event: CallTurnEvent, session: CallSessionState
    ) -> CallState:
        current = session.state
        if event.close_call:
            return CallState.CLOSED
        if event.escalate_to_human:
            return CallState.ESCALATED
        if current in (CallState.ESCALATED, CallState.CLOSED):
            return current

        if event.auth_failed:
            session.failed_auth_attempts += 1
            return CallState.UNVERIFIED if current == CallState.GREETING else current
        if event.auth_verified:
            session.failed_auth_attempts = 0
            return CallState.AUTHENTICATED
        if current == CallState.GREETING:
            return CallState.UNVERIFIED
        return current

    def _check_tool_call(self, tool: ToolCall, state: CallState) -> str | None:
        if tool.authorized_role not in ALLOWED_AGENT_ROLES:
            return f"INV-04: Unauthorized role '{tool.authorized_role}' for tool '{tool.name}'"
        if tool.name in SENSITIVE_TOOLS and state != CallState.AUTHENTICATED:
            return f"INV-04: Sensitive tool '{tool.name}' called in state {state.value}"
        if tool.name in ("issue_refund", "waive_fee"):
            raw_amount = tool.arguments.get("amount", 0)
            if isinstance(raw_amount, bool):
                return f"INV-04: Invalid boolean amount '{raw_amount}' for '{tool.name}'"
            try:
                amount = float(raw_amount)
            except (TypeError, ValueError):
                return f"INV-04: Invalid non-numeric amount '{raw_amount}' for '{tool.name}'"
            if not math.isfinite(amount) or amount < 0 or amount > MAX_REFUND_AMOUNT:
                return (
                    f"INV-04: Tool '{tool.name}' amount {amount} exceeds "
                    f"[0, {MAX_REFUND_AMOUNT}] bound"
                )
        return None
