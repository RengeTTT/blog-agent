from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    postId: str
    title: str
    url: str
    section: str | None = None
    anchor: str | None = None
    snippet: str | None = None


class HistoryTurn(BaseModel):
    """BFF 注入的短期会话轮次；浏览器不直接提供。"""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    requestId: str | None = Field(default=None, max_length=128)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=12)


class MetaEvent(BaseModel):
    requestId: str
    model: str


class TokenEvent(BaseModel):
    text: str


class UsageEvent(BaseModel):
    promptTokens: int
    completionTokens: int
    totalTokens: int


class ErrorEvent(BaseModel):
    message: str