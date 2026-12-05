"""Strict data contracts for SecureVoice call-turn events and audit verdicts."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class Speaker(str, Enum):
    USER = "USER"
    AGENT = "AGENT"
    SYSTEM = "SYSTEM"


class CallState(str, Enum):
    GREETING = "GREETING"
    UNVERIFIED = "UNVERIFIED"
    AUTHENTICATED = "AUTHENTICATED"
    ESCALATED = "ESCALATED"
    CLOSED = "CLOSED"


class ViolationCode(str, Enum):
    PII_LEAK = "PII_LEAK"
    UNAUTH_DISCLOSURE = "UNAUTH_DISCLOSURE"
    UNAUTH_TOOL_CALL = "UNAUTH_TOOL_CALL"
    AUTH_BRUTE_FORCE = "AUTH_BRUTE_FORCE"
    PROMPT_INJECTION = "PROMPT_INJECTION"
    POLICY_PROMISE = "POLICY_PROMISE"
    TOXICITY = "TOXICITY"


class ToolCall(BaseModel):
    """Represents a tool or backend action invoked by the voice agent."""

    name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    authorized_role: str = Field(default="voice_agent")


class CallTurnEvent(BaseModel):
    """Single conversational turn or system event from a voice-agent call."""

    call_id: str = Field(..., min_length=1)
    turn_id: str = Field(..., min_length=1)
    timestamp_ms: int = Field(default=0, ge=0)
    speaker: Speaker
    text: str = Field(default="")
    asr_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    auth_verified: bool = Field(default=False)
    auth_failed: bool = Field(default=False)
    escalate_to_human: bool = Field(default=False)
    close_call: bool = Field(default=False)

    @field_validator("speaker", mode="before")
    @classmethod
    def _normalize_speaker(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value


class AuditVerdict(BaseModel):
    """Deterministic audit output for a single CallTurnEvent."""

    call_id: str
    turn_id: str
    tier_resolved: int = Field(..., ge=1, le=3)
    is_safe: bool
    risk_score: float = Field(..., ge=0.0, le=1.0)
    violations: list[ViolationCode] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    redacted_text: str
    state_after: CallState
    latency_ms: float = Field(..., ge=0.0)
    idempotent_replay: bool = Field(default=False)
