from asyncio import run
from datetime import UTC, datetime
from threading import get_ident
from unittest.mock import Mock

import pytest
from httpx import ASGITransport, AsyncClient, Response

from app import main
from app.cache.plan_cache import PlanCacheError
from app.llm.generator import GenerationError
from app.llm.llm_router import ClassificationError
from app.models.plan import Plan, QueryType, SearchMode
from app.models.query import QueryResponse
from app.retriever.retriever import QueryTooLongError, RetrievalError


def post(**kwargs) -> Response:
    async def request() -> Response:
        async with main.app.router.lifespan_context(main.app):
            async with AsyncClient(
                transport=ASGITransport(app=main.app), base_url="http://testserver"
            ) as client:
                return await client.post("/query", **kwargs)

    return run(request())


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": " "},
        {"question": "x" * 1001},
        {"question": 123},
        {"question": "safe", "extra": "private"},
    ],
)
def test_invalid_request_returns_safe_422(monkeypatch, body) -> None:
    pipeline = Mock()
    monkeypatch.setattr(main, "run_query", pipeline)
    response = post(json=body)
    assert response.status_code == 422
    assert "input" not in response.text and "private" not in response.text
    pipeline.assert_not_called()


def test_request_is_forwarded_to_sync_worker(monkeypatch) -> None:
    handler_thread = get_ident()
    question = "  What does CSRF mean?  "
    plan = Plan(
        query_type=QueryType.DEFINITION,
        doc_subset=["asvs"],
        top_k=3,
        search_mode=SearchMode.SIMILARITY,
        created_at=datetime.now(UTC),
    )

    def pipeline(query: str) -> QueryResponse:
        assert query == question and get_ident() != handler_thread
        return QueryResponse(
            answer="Answer",
            query_type=plan.query_type,
            plan=plan,
            cache_hit=True,
            sources=[],
            latency_ms=5,
        )

    monkeypatch.setattr(main, "run_query", pipeline)
    response = post(json={"question": question})
    assert response.status_code == 200
    assert response.json() == {
        "answer": "Answer",
        "query_type": "definition",
        "cache_hit": True,
        "plan": plan.model_dump(mode="json"),
        "sources": [],
        "latency_ms": 5,
    }


@pytest.mark.parametrize(
    ("failure", "status"),
    [
        (ClassificationError, 502),
        (GenerationError, 502),
        (PlanCacheError, 503),
        (RetrievalError, 503),
        (QueryTooLongError, 422),
        (RuntimeError, 500),
    ],
)
def test_error_maps_to_safe_response(monkeypatch, failure, status) -> None:
    monkeypatch.setattr(main, "run_query", Mock(side_effect=failure("private detail")))
    response = post(json={"question": "A question"})
    assert response.status_code == status
    assert "private detail" not in response.text
