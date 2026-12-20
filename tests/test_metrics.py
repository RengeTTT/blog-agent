from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.metrics import metrics, render_metrics


def test_metrics_endpoint_is_internal_plaintext(client: TestClient):
    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    body = response.text
    assert "agent_requests_total" in body
    assert "agent_request_duration_seconds" in body
    assert "agent_first_token_seconds" in body
    assert "agent_stage_duration_seconds" in body


def test_record_stream_emits_low_cardinality_metrics():
    metrics.record_stream(
        route="rag",
        duration_ms=1200,
        first_token_ms=450,
        stage_ms={"route": 100, "retrieve": 80, "grade": 20, "rewrite": 0},
        hits=2,
        fallback=True,
        no_answer=False,
        grader_verdict="pass",
        rewrites=1,
        citations=2,
        prompt_tokens=30,
        completion_tokens=10,
    )

    text = render_metrics().decode("utf-8")
    assert 'agent_requests_total{route="rag"}' in text
    assert "agent_router_fallback_total" in text
    assert 'agent_grader_verdict_total{verdict="pass"}' in text
    assert "agent_citations_total" in text
    assert 'agent_llm_tokens_total{type="prompt"}' in text
    assert 'agent_llm_tokens_total{type="completion"}' in text


def test_record_error_metrics_do_not_raise():
    metrics.record_request_error("RuntimeError")
    metrics.record_llm_error("TimeoutError")
    text = render_metrics().decode("utf-8")
    assert 'agent_request_errors_total{error_type="RuntimeError"}' in text
    assert 'agent_llm_errors_total{error_type="TimeoutError"}' in text


def test_failed_stream_does_not_count_as_successful_request(client):
    from app.core.metrics import metrics

    before = metrics.requests_total.labels(route="direct")._value.get()
    metrics.record_stream(
        route="direct",
        duration_ms=100,
        first_token_ms=None,
        stage_ms={},
        hits=0,
        fallback=False,
        no_answer=False,
        grader_verdict="skipped",
        rewrites=0,
        citations=0,
        success=False,
    )
    after = metrics.requests_total.labels(route="direct")._value.get()
    assert after == before
