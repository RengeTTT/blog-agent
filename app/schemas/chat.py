from __future__ import annotations

from pydantic import BaseModel, Field


class Citation(BaseModel):
    postId: str
    title: str
    url: str
    anchor: str | None = None
    snippet: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    requestId: str | None = Field(default=None, max_length=128)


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