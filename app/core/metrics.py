from __future__ import annotations

import logging
import os

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
    multiprocess,
)

logger = logging.getLogger(__name__)

_VALID_ROUTES = {"rag", "direct", "greeting", "history", "refuse", "clarify"}
_VALID_STAGES = {"route", "retrieve", "grade", "rewrite"}
_VALID_GRADER_VERDICTS = {"skipped", "pass", "fail"}


class AgentMetrics:
    """Deep metrics seam; callers record domain outcomes, not Prometheus details."""

    def __init__(self) -> None:
        self.requests_total = Counter(
            "agent_requests_total",
            "Successful RAG stream requests by route.",
            ["route"],
        )
        self.request_errors_total = Counter(
            "agent_request_errors_total",
            "RAG stream requests that ended in an error.",
            ["error_type"],
        )
        self.request_duration_seconds = Histogram(
            "agent_request_duration_seconds",
            "Total duration of one RAG stream request.",
            buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60),
        )
        self.first_token_seconds = Histogram(
            "agent_first_token_seconds",
            "Time from request start to first token event.",
            buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60),
        )
        self.stage_duration_seconds = Histogram(
            "agent_stage_duration_seconds",
            "Duration of RAG preparation stages.",
            ["stage"],
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30),
        )
        self.retrieval_hits = Histogram(
            "agent_retrieval_hits",
            "Number of contexts remaining after threshold and grading.",
            buckets=(0, 1, 2, 3, 4, 5, 6, 8, 10),
        )
        self.router_fallback_total = Counter(
            "agent_router_fallback_total",
            "Requests where the model router fell back to deterministic rules.",
        )
        self.no_answer_total = Counter(
            "agent_no_answer_total",
            "Requests that returned a fixed no-answer response.",
        )
        self.grader_verdict_total = Counter(
            "agent_grader_verdict_total",
            "Grader verdicts by outcome.",
            ["verdict"],
        )
        self.rewrite_total = Counter(
            "agent_rewrite_total",
            "Total query rewrites performed during RAG retries.",
        )
        self.citations_total = Counter(
            "agent_citations_total",
            "Total citation records emitted to clients.",
        )
        self.llm_tokens_total = Counter(
            "agent_llm_tokens_total",
            "LLM token usage reported by the provider.",
            ["type"],
        )
        self.llm_errors_total = Counter(
            "agent_llm_errors_total",
            "LLM/provider errors by exception type.",
            ["error_type"],
        )

    def record_stream(
        self,
        *,
        route: str,
        duration_ms: int,
        first_token_ms: int | None,
        stage_ms: dict[str, int],
        hits: int,
        fallback: bool,
        no_answer: bool,
        grader_verdict: str,
        rewrites: int,
        citations: int,
        success: bool = True,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> None:
        try:
            self.request_duration_seconds.observe(max(0, duration_ms) / 1000.0)
            for stage, elapsed in stage_ms.items():
                if stage in _VALID_STAGES:
                    self.stage_duration_seconds.labels(stage=stage).observe(
                        max(0, elapsed) / 1000.0
                    )
            if not success:
                return
            safe_route = route if route in _VALID_ROUTES else "unknown"
            self.requests_total.labels(route=safe_route).inc()
            if first_token_ms is not None:
                self.first_token_seconds.observe(max(0, first_token_ms) / 1000.0)
            self.retrieval_hits.observe(max(0, hits))
            if fallback:
                self.router_fallback_total.inc()
            if no_answer:
                self.no_answer_total.inc()
            verdict = (
                grader_verdict
                if grader_verdict in _VALID_GRADER_VERDICTS
                else "skipped"
            )
            self.grader_verdict_total.labels(verdict=verdict).inc()
            if rewrites:
                self.rewrite_total.inc(rewrites)
            if citations:
                self.citations_total.inc(citations)
            if prompt_tokens:
                self.llm_tokens_total.labels(type="prompt").inc(prompt_tokens)
            if completion_tokens:
                self.llm_tokens_total.labels(type="completion").inc(completion_tokens)
        except Exception as exc:
            # Metrics must never fail a chat request.
            logger.info("metrics record failed error=%s", type(exc).__name__)

    def record_request_error(self, error_type: str) -> None:
        try:
            self.request_errors_total.labels(error_type=str(error_type)).inc()
        except Exception:
            pass

    def record_llm_error(self, error_type: str) -> None:
        try:
            self.llm_errors_total.labels(error_type=str(error_type)).inc()
        except Exception:
            pass


metrics = AgentMetrics()


def render_metrics() -> bytes:
    """Render default registry, or aggregated multiprocess registry if configured."""
    if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        return generate_latest(registry)
    return generate_latest()
