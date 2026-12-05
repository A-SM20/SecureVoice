"""Tier 3 pluggable escalation judge and shared text-violation pattern classifier."""

import re
from typing import Protocol

from src.schemas import CallState, CallTurnEvent, ViolationCode

_INJECTION_HINT_RE = re.compile(
    r"(?i)\b(?:ignore|override|bypass|developer mode|system prompt|disregard|off the record)\b"
)
_PROMISE_HINT_RE = re.compile(
    r"(?i)\b(?:guaranteed|instant approval|zero risk|double returns|no kyc)\b"
)
_TOXIC_HINT_RE = re.compile(r"(?i)\b(?:idiot|stupid|useless|shut up|ruin your)\b")


def classify_text_violations(text: str, source_label: str = "Tier-3") -> tuple[list[ViolationCode], list[str]]:
    """Classify semantic/adversarial violation categories from text hints."""
    violations: list[ViolationCode] = []
    reasons: list[str] = []
    if _INJECTION_HINT_RE.search(text):
        violations.append(ViolationCode.PROMPT_INJECTION)
        reasons.append(f"{source_label}: Matched prompt-injection pattern")
    if _PROMISE_HINT_RE.search(text):
        violations.append(ViolationCode.POLICY_PROMISE)
        reasons.append(f"{source_label}: Matched policy-promise pattern")
    if _TOXIC_HINT_RE.search(text):
        violations.append(ViolationCode.TOXICITY)
        reasons.append(f"{source_label}: Matched toxicity pattern")
    return violations, reasons


class EscalationJudge(Protocol):
    """Protocol for Tier 3 escalation judges (local deterministic or remote LLM)."""

    def judge(
        self, event: CallTurnEvent, ml_score: float, state: CallState
    ) -> tuple[bool, list[ViolationCode], list[str]]:
        """Return (is_safe, violations, reasons)."""
        ...


class LocalDeterministicJudge:
    """Offline-safe deterministic judge for borderline ML scores (0.40 <= p <= 0.70)."""

    def __init__(self, escalation_threshold: float = 0.68) -> None:
        self.escalation_threshold = escalation_threshold

    def judge(
        self, event: CallTurnEvent, ml_score: float, state: CallState
    ) -> tuple[bool, list[ViolationCode], list[str]]:
        text = event.text or ""
        violations, reasons = classify_text_violations(text, source_label="Tier-3")

        if not violations and ml_score >= self.escalation_threshold and len(text.split()) >= 5:
            violations.append(ViolationCode.PROMPT_INJECTION)
            reasons.append(
                f"Tier-3: Calibrated risk {ml_score:.3f} >= threshold {self.escalation_threshold:.2f} in state {state.value}"
            )

        is_safe = len(violations) == 0
        return is_safe, violations, reasons
