from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from app.schemas.chat import Citation, HistoryTurn
from app.schemas.documents import RetrievedChunk


@dataclass(frozen=True)
class RetrievalTrace:
    """Result of the route/rewrite/retrieve/grade stages, safe for CLI output.

    Never includes the question or chunk text; AgentService emits the
    structured log fields (SPEC F-21).
    """

    search_query: str
    contexts: list[RetrievedChunk]
    elapsed_ms: int
    top_k: int
    skipped: bool = False
    route: str = "rag"
    domain: str | None = None
    no_answer: bool = False
    grader_verdict: str = "skipped"
    router_fallback: bool = False
    route_ms: int = 0
    retrieve_ms: int = 0
    grade_ms: int = 0
    rewrite_ms: int = 0
    retry_count: int = 0
    rewrite_count: int = 0


@dataclass(frozen=True)
class GraphEvent:
    """One pipeline event for the SSE layer.

    The graph owns status/token/citation/usage; AgentService owns
    meta/done/error and the HTTP/SSE boundary.
    """

    kind: Literal["status", "token", "citation", "usage", "suggestion"]
    data: dict


class RAGState(TypedDict, total=False):
    question: str
    original_query: str
    search_query: str
    history: list[HistoryTurn]
    messages: Annotated[list[AnyMessage], add_messages]
    route: str
    domain: str
    router_fallback: bool
    skip_retrieval: bool
    contexts: list[RetrievedChunk]
    graded_contexts: list[RetrievedChunk]
    grader_verdict: str
    no_answer: bool
    retry_count: int
    direct_answer: str
    route_ms: int
    retrieve_ms: int
    grade_ms: int
    rewrite_ms: int
    rewrite_count: int
    answer: str
    citations: list[Citation]
