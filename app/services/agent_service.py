from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator

from app.clients.llm import LLMProvider
from app.core.config import Settings
from app.graph.rag_graph import RAGGraph
from app.repositories.vector_repository import VectorRepository
from app.utils.sse import sse

logger = logging.getLogger(__name__)


class AgentService:
    def __init__(
        self,
        settings: Settings,
        vectors: VectorRepository,
        llm: LLMProvider,
    ) -> None:
        self.settings = settings
        self.vectors = vectors
        self.llm = llm
        self.graph = RAGGraph(
            vectors=vectors,
            llm=llm,
            top_k=settings.top_k,
            max_context_chunks=settings.max_context_chunks,
        )

    def ready(self) -> bool:
        return self.vectors.ready() and self.llm.ready()

    def stream_sse(self, question: str, request_id: str | None = None) -> Iterator[str]:
        request_id = request_id or str(uuid.uuid4())
        yield sse("meta", {"requestId": request_id, "model": self.llm.model})
        try:
            contexts = self.graph.retrieve_contexts(question)
            answer_parts: list[str] = []
            thinking = False

            # Always give the model a chance to answer greetings, identity and
            # capability questions. The prompt still requires grounding for
            # blog facts and forbids inventing unsupported article claims.
            try:
                for delta in self.llm.stream_complete(question, contexts):
                    if delta.kind == "reasoning":
                        if not thinking:
                            thinking = True
                            yield sse("status", {"stage": "thinking"})
                        continue
                    if not delta.text:
                        continue
                    if thinking:
                        thinking = False
                    answer_parts.append(delta.text)
                    yield sse("token", {"text": delta.text})
            except Exception as exc:
                # Some free/OpenAI-compatible gateways reject stream=true.
                # Keep the error, then try a normal completion below.
                logger.info(
                    "llm stream unavailable requestId=%s error=%s; falling back",
                    request_id,
                    type(exc).__name__,
                )

            if not answer_parts:
                # Non-SSE gateways and gateways without stream support still
                # produce a usable answer through the normal completion path.
                fallback = self.llm.complete(question, contexts)
                if fallback:
                    answer_parts.append(fallback)
                    for start in range(0, len(fallback), 8):
                        yield sse("token", {"text": fallback[start:start + 8]})

            answer = "".join(answer_parts).strip()
            final_answer = self.graph.finalize_answer(answer, contexts)
            if not answer_parts and final_answer:
                # No upstream token was emitted (no context or empty answer);
                # still emit the guardrail answer through the same token event.
                for start in range(0, len(final_answer), 8):
                    yield sse("token", {"text": final_answer[start:start + 8]})

            for citation in self.graph.citations_for(final_answer, contexts):
                yield sse("citation", citation.model_dump(exclude_none=True))
            yield sse("done", {})
        except Exception as exc:
            # Do not log the user's question or answer; the class/message is
            # enough to distinguish LLM, Redis retrieval and graph failures.
            logger.warning(
                "agent stream failed requestId=%s error=%s: %s",
                request_id,
                type(exc).__name__,
                str(exc)[:500],
                exc_info=True,
            )
            yield sse("error", {"message": "回答生成失败，请稍后重试。"})