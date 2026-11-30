import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from threading import Barrier
from unittest.mock import Mock
from uuid import uuid4

import pytest
from httpx import Response
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from opentelemetry.sdk.trace.export import SpanExportResult
from starlette.testclient import TestClient

from app import main
from app.cache import plan_cache
from app.classifier import classifier
from app.config import Settings
from app.llm import generator, llm_router
from app.models.plan import Classification, Plan, PlanDecision, QueryType, SearchMode
from app.observability import tracing
from app.planning import planner

PRIVATE = "sensitive-test-data"
PLAN = Plan(
    query_type=QueryType.POLICY,
    doc_subset=["asvs"],
    top_k=4,
    search_mode=SearchMode.SIMILARITY,
    created_at=datetime.now(UTC),
)


@pytest.fixture
def telemetry(monkeypatch):
    spans = []
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", f"test-public-{uuid4()}")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "test-secret")

    def export(_exporter, batch):
        spans.extend(batch)
        return SpanExportResult.SUCCESS

    monkeypatch.setattr(tracing.OTLPSpanExporter, "export", export)
    client = tracing.create_client(Settings())
    assert client is not None
    yield client, spans
    client.shutdown()


def metadata(span):
    prefix = "langfuse.observation.metadata."
    return {
        key.removeprefix(prefix): json.loads(value)
        for key, value in span.attributes.items()
        if key.startswith(prefix)
    }


@pytest.mark.parametrize("key", [None, "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"])
def test_disabled_or_missing_configuration(monkeypatch, key):
    # Environment fields are reset by the test fixtures, including the real keys.
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "test-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "test-secret")
    if key is None:
        monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    else:
        monkeypatch.delenv(key)
    factory = Mock()
    monkeypatch.setattr(tracing, "Langfuse", factory)
    assert tracing.create_client(Settings()) is None
    factory.assert_not_called()


@pytest.fixture
def pipeline(monkeypatch):
    redis = Mock()
    redis.get.side_effect = [None, None, PLAN.model_dump_json()]
    redis.eval.return_value = 1
    redis.lock.return_value.acquire.return_value = True
    monkeypatch.setattr(plan_cache, "_redis_client", lambda: redis)

    def retrieve(plan, question):
        assert plan.query_type is QueryType.POLICY
        return [
            Document(
                page_content=f"{PRIVATE}: {question}",
                metadata={
                    "source": "asvs",
                    "file": "document.md",
                    "section_title": "Section",
                    "chunk_id": "chunk",
                },
            )
        ]

    monkeypatch.setattr("app.pipeline.execute_plan", retrieve)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-secret")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-secret")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    for chain in (
        classifier._classifier_chain,
        planner._planner_chain,
        generator._generation_chain,
    ):
        chain.cache_clear()
    yield redis
    for chain in (
        classifier._classifier_chain,
        planner._planner_chain,
        generator._generation_chain,
    ):
        chain.cache_clear()


def model(provider, *, fail=False):
    def factory(**_):
        client = Mock()

        def structured(schema, **_):
            values = {
                Classification: Classification(query_type="policy"),
                PlanDecision: PlanDecision(
                    doc_subset=["asvs"], top_k=4, search_mode="similarity"
                ),
                generator.AnswerDraft: generator.AnswerDraft(
                    answer=PRIVATE, citation_ids=["S1"], insufficient_context=False
                ),
            }
            chat = FakeMessagesListChatModel(
                responses=[
                    AIMessage(
                        content=PRIVATE,
                        usage_metadata={
                            "input_tokens": 10,
                            "output_tokens": 5,
                            "total_tokens": 15,
                        },
                    )
                ]
            )

            def invoke(prompt, config):
                tracing.HTTP_HOOKS["request"][0](None)
                if provider == "gemini" and fail:
                    tracing.HTTP_HOOKS["response"][0](
                        Response(
                            503,
                            json={
                                "usageMetadata": {
                                    "promptTokenCount": 2,
                                    "totalTokenCount": 2,
                                },
                                "body": PRIVATE,
                            },
                        )
                    )
                    tracing.HTTP_HOOKS["request"][0](None)
                    tracing.HTTP_HOOKS["response"][0](Response(429, text=PRIVATE))
                    error = RuntimeError(PRIVATE)
                    error.status_code = 429
                    raise error
                tracing.HTTP_HOOKS["response"][0](Response(200))
                chat.invoke(prompt, config=config)
                return values[schema]

            return RunnableLambda(invoke)

        client.with_structured_output.side_effect = structured
        return client

    return factory


def test_request_traces_have_stages_usage_and_no_sensitive_content(
    telemetry, pipeline, monkeypatch
):
    client, spans = telemetry
    monkeypatch.setattr(
        llm_router, "ChatGoogleGenerativeAI", model("gemini", fail=True)
    )
    monkeypatch.setattr(llm_router, "ChatGroq", model("groq"))
    with TestClient(main.app) as http:
        assert (
            http.post("/query", json={"question": f"{PRIVATE} miss"}).json()[
                "cache_hit"
            ]
            is False
        )
        assert (
            http.post("/query", json={"question": f"{PRIVATE} hit"}).json()["cache_hit"]
            is True
        )
        assert (
            http.post("/query", json={"question": " ", "secret": PRIVATE}).status_code
            == 422
        )
    client.flush()

    roots = [span for span in spans if span.name == "query"]
    assert len(roots) == 3
    assert all(span.parent is None for span in roots)
    for span in spans:
        assert not span.events
        assert not span.instrumentation_scope.attributes
        assert PRIVATE not in span.to_json() and "test-secret" not in span.to_json()
        assert "test-public-" not in span.to_json()
        assert not any(
            key.endswith((".input", ".output"))
            for key in span.attributes
            if ".usage_details" not in key and ".cost_details" not in key
        )

    for root in roots:
        root_meta = metadata(root)
        group = [
            span
            for span in spans
            if span.context.trace_id == root.context.trace_id and span is not root
        ]
        if root_meta["http_status"] == 422:
            assert root_meta["status"] == "failure" and not group
            continue
        assert root_meta["fallback_used"] and root_meta["query_type"] == "policy"
        assert root_meta["retrieved_chunks"] == 1
        stages = {
            span.name: span
            for span in group
            if span.parent.span_id == root.context.span_id
        }
        assert set(stages) == {
            "classification",
            "plan_cache",
            "retrieval",
            "generation",
        }
        assert metadata(stages["plan_cache"])["lookup_ms"] >= 0
        planning = [span for span in group if span.name == "planning"]
        expected_calls = 2 if root_meta["cache_hit"] else 3
        assert len(planning) == expected_calls - 2
        if planning:
            assert planning[0].parent.span_id == stages["plan_cache"].context.span_id
        for name in ("groq", "gemini"):
            calls = [span for span in group if span.name == name]
            assert len(calls) == expected_calls
            for call in calls:
                data = metadata(call)
                stage = (
                    planning[0]
                    if data["operation"] == "planning"
                    else stages[data["operation"]]
                )
                assert call.parent.span_id == stage.context.span_id
                assert data["usage_available"]
                if name == "groq":
                    assert data["fallback"] and data["retry_count"] == 0
                    assert data["cost_kind"] == "estimated_list_price_usd"
                    assert json.loads(
                        call.attributes["langfuse.observation.usage_details"]
                    ) == {"input": 10, "output": 5, "total": 15}
                else:
                    assert data["retry_count"] == 1 and data["status"] == "failure"
                    assert [
                        attempt["http_status"] for attempt in data["http_attempts"]
                    ] == [503, 429]
                    assert json.loads(
                        call.attributes["langfuse.observation.usage_details"]
                    ) == {"input": 2, "total": 2}


def test_concurrent_traces_keep_their_own_children(telemetry):
    client, spans = telemetry
    barrier = Barrier(2)

    def run(index):
        with tracing.query_trace(client):
            tracing.record_query(top_k=index)
            barrier.wait(timeout=3)
            with tracing.observe("retrieval") as observation:
                observation.metadata["retrieved_chunks"] = index

    with ThreadPoolExecutor(2) as executor:
        list(executor.map(run, (3, 5)))
    client.flush()
    roots = [span for span in spans if span.name == "query"]
    assert len(roots) == 2 and roots[0].context.trace_id != roots[1].context.trace_id
    for root in roots:
        (child,) = [
            span
            for span in spans
            if span.name == "retrieval"
            and span.context.trace_id == root.context.trace_id
        ]
        assert metadata(root)["top_k"] == metadata(child)["retrieved_chunks"]
        assert child.parent.span_id == root.context.span_id


def test_telemetry_errors_do_not_change_successful_request(monkeypatch):
    client = Mock()

    @contextmanager
    def unavailable(**_):
        raise RuntimeError(PRIVATE)
        yield

    client.start_as_current_observation.side_effect = unavailable
    client.flush.side_effect = RuntimeError(PRIVATE)
    monkeypatch.setattr(main, "create_client", lambda _settings: client)
    monkeypatch.setattr(
        main,
        "run_query",
        Mock(
            return_value={
                "answer": "ok",
                "query_type": "policy",
                "cache_hit": True,
                "plan": PLAN,
                "sources": [],
                "latency_ms": 1,
            }
        ),
    )
    with TestClient(main.app) as http:
        assert http.post("/query", json={"question": PRIVATE}).status_code == 200
    client.flush.assert_called_once()
