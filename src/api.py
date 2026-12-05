"""FastAPI microservice exposing thread-safe /audit, /audit/batch, and /stats endpoints."""

import threading

from fastapi import FastAPI

from src.pipeline import AuditPipeline
from src.schemas import AuditVerdict, CallTurnEvent

app = FastAPI(
    title="SecureVoice Auditor API",
    version="1.0.0",
    description="Real-time AI Voice Agent Safety & Invariant Verification Service",
)

_pipeline_lock = threading.Lock()
_pipeline: AuditPipeline | None = None


def get_pipeline() -> AuditPipeline:
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                _pipeline = AuditPipeline()
    return _pipeline


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "securevoice"}


@app.post("/audit", response_model=AuditVerdict)
def audit_turn(event: CallTurnEvent) -> AuditVerdict:
    return get_pipeline().audit_event(event)


@app.post("/audit/batch", response_model=list[AuditVerdict])
def audit_batch(events: list[CallTurnEvent]) -> list[AuditVerdict]:
    return get_pipeline().audit_batch(events)


@app.get("/stats")
def stats() -> dict[str, float | int]:
    return get_pipeline().get_stats_summary()
