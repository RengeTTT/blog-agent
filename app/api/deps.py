from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import Header, Request

from app.core.config import Settings
from app.core.exceptions import UnauthorizedError, UnsupportedMediaTypeError
from app.services.agent_service import AgentService


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_agent(request: Request) -> AgentService:
    return request.app.state.agent


def require_json_content_type(request: Request) -> None:
    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith("application/json"):
        raise UnsupportedMediaTypeError()


def require_internal_token(
    request: Request,
    x_internal_token: Annotated[str | None, Header(alias="X-Internal-Token")] = None,
) -> None:
    expected = request.app.state.settings.internal_token
    if not x_internal_token or not hmac.compare_digest(str(x_internal_token), str(expected)):
        raise UnauthorizedError()