from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, Response

from app.api.deps import get_agent
from app.core.metrics import render_metrics
from app.services.agent_service import AgentService

router = APIRouter()


@router.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@router.get("/readyz")
def readyz(agent: AgentService = Depends(get_agent)):
    reason = agent.readiness_reason()
    if reason is None:
        return {"status": "ready"}
    return JSONResponse(
        status_code=503,
        content={"status": "not_ready", "reason": reason},
    )


@router.get("/metrics")
def prometheus_metrics() -> Response:
    # Internal-only Prometheus endpoint: never expose via nginx/public ports.
    return Response(
        content=render_metrics(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )