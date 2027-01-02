from __future__ import annotations

import logging

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool

from app.clients.agent_llm import AgentModel, _history_from_messages
from app.graph.rag_run.rules import _normalize_domain, detect_domain, rule_route
from app.graph.rag_run.tools import _DECLINE_TOOL_NAME, _RETRIEVE_TOOL_NAME
from app.schemas.chat import HistoryTurn
from app.schemas.documents import RetrievedChunk

logger = logging.getLogger("app.graph.rag_graph")


class FallbackAgentModel:
    """Model-seam adapter that owns router failure fallback."""

    def __init__(self, primary: AgentModel) -> None:
        self.primary = primary

    def ready(self) -> bool:
        return self.primary.ready()

    def grade(
        self,
        question: str,
        contexts: list[RetrievedChunk],
    ) -> list[bool]:
        return self.primary.grade(question, contexts)

    def rewrite(self, question: str, history: list[HistoryTurn]) -> str:
        return self.primary.rewrite(question, history)

    def suggest(self, question: str, answer: str) -> list[str]:
        try:
            return self.primary.suggest(question, answer)
        except Exception as exc:
            logger.info("agent suggestions unavailable error=%s", type(exc).__name__)
            return []

    def decide(
        self,
        messages: list[BaseMessage],
        tools: list[BaseTool],
    ) -> AIMessage:
        try:
            ai = self.primary.decide(messages, tools)
            if not isinstance(ai, AIMessage):
                raise TypeError("router returned non-AIMessage")
            return ai
        except Exception as exc:
            logger.info("agent router unavailable error=%s", type(exc).__name__)
            question, _history = _history_from_messages(messages)
            return self._fallback_decision(question)

    def _fallback_decision(self, question: str) -> AIMessage:
        route, domain = rule_route(question)
        route = route or "rag"
        if route == "refuse":
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": _DECLINE_TOOL_NAME,
                        "args": {"reason": "out_of_scope"},
                        "id": "call_fallback_decline",
                        "type": "tool_call",
                    }
                ],
                additional_kwargs={
                    "route": route,
                    "domain": "unknown",
                    "router_fallback": True,
                },
            )
        if route == "rag":
            resolved_domain = domain or detect_domain(question) or "unknown"
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": _RETRIEVE_TOOL_NAME,
                        "args": {"query": question, "domain": resolved_domain},
                        "id": "call_fallback_retrieve",
                        "type": "tool_call",
                    }
                ],
                additional_kwargs={
                    "route": "rag",
                    "domain": resolved_domain,
                    "router_fallback": True,
                },
            )
        resolved_domain = _normalize_domain(domain) or "unknown"
        return AIMessage(
            content="",
            additional_kwargs={
                "route": route,
                "domain": resolved_domain,
                "router_fallback": True,
            },
        )
