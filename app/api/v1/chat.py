from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.api.deps import (
    get_agent,
    get_settings,
    require_internal_token,
    require_json_content_type,
)
from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError, ValidationAppError
from app.schemas.chat import ChatRequest
from app.services.agent_service import AgentService

router = APIRouter()


@router.post("/chat/stream")
def chat_stream(
    payload: ChatRequest,
    agent: AgentService = Depends(get_agent),
    settings: Settings = Depends(get_settings),
    _: None = Depends(require_json_content_type),
    __: None = Depends(require_internal_token),
) -> StreamingResponse:
    message = payload.message.strip()
    if not message:
        raise ValidationAppError("message is required")
    if len(message) > settings.max_message_chars:
        raise ValidationAppError("message too long")
    if not agent.ready():
        raise ServiceUnavailableError()

    return StreamingResponse(
        agent.stream_sse(message, payload.requestId, payload.history),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )