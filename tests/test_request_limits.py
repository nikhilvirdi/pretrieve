import asyncio
from threading import Event
from time import monotonic
from unittest.mock import Mock

import pytest
from httpx import ASGITransport, AsyncClient

from app import main, pipeline
from app.cache import plan_cache
from app.config import Settings
from app.request_limits import (
    QueryBudget,
    QueryDeadlineExceeded,
    check_deadline,
    query_budget,
)
from app.retriever.retriever import QueryTooLongError


def client_context():
    return AsyncClient(
        transport=ASGITransport(app=main.app), base_url="http://testserver"
    )


def test_body_limit_and_malformed_json_precede_any_work(monkeypatch, serving):
    monkeypatch.setenv("QUERY_BODY_BYTES", "256")
    redis = Mock()
    monkeypatch.setattr(plan_cache, "_redis_client", redis)

    async def chunks():
        yield b"{" * 200
        yield b" " * 57

    async def exercise():
        async with main.app.router.lifespan_context(main.app), client_context() as http:
            assert (await http.post("/query", content=b"x" * 257)).status_code == 413
            assert (await http.post("/v2/query", content=chunks())).status_code == 413
            mismatch = await http.post(
                "/query", content=b"{}", headers={"content-length": "3"}
            )
            assert mismatch.status_code == 400
            malformed = await http.post(
                "/query", content=b"{", headers={"content-type": "application/json"}
            )
            assert malformed.status_code == 422
            assert (
                await http.post("/query", json={"question": " "})
            ).status_code == 422

    asyncio.run(exercise())
    serving.assert_not_called()
    redis.assert_not_called()


def test_token_limit_precedes_classification_and_redis(monkeypatch):
    monkeypatch.setenv("INFERENCE_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("GROQ_API_KEY", "fixture")
    tokenize = Mock(side_effect=QueryTooLongError("private detail"))
    provider = Mock()
    redis = Mock()
    monkeypatch.setattr(pipeline, "validate_query_tokens", tokenize)
    monkeypatch.setattr(pipeline, "classify", provider)
    monkeypatch.setattr(plan_cache, "_redis_client", redis)

    token = query_budget.set(
        QueryBudget(monotonic() + 30, Settings().inference_profile())
    )
    try:
        with pytest.raises(QueryTooLongError):
            pipeline.run_query("too many tokens")
    finally:
        query_budget.reset(token)
    tokenize.assert_called_once_with("too many tokens")
    provider.assert_not_called()
    redis.assert_not_called()


def test_body_read_deadline_precedes_inference(monkeypatch, serving):
    monkeypatch.setenv("QUERY_BODY_TIMEOUT_SECONDS", "0.05")

    async def slow_body():
        yield b"{"
        await asyncio.Event().wait()

    async def exercise():
        async with main.app.router.lifespan_context(main.app), client_context() as http:
            response = await asyncio.wait_for(
                http.post("/query", content=slow_body()), 2
            )
            assert response.status_code == 408

    asyncio.run(exercise())
    serving.assert_not_called()


def test_unconfigured_inference_is_unavailable_without_work(monkeypatch):
    work = Mock()
    monkeypatch.setattr(pipeline, "classify", work)
    monkeypatch.setattr(pipeline, "validate_query_tokens", work)
    monkeypatch.setattr(plan_cache, "_redis_client", work)

    async def exercise():
        async with main.app.router.lifespan_context(main.app), client_context() as http:
            response = await http.post("/query", json={"question": "Question"})
            assert response.status_code == 503

    asyncio.run(exercise())
    work.assert_not_called()


def test_http_timeout_keeps_slot_until_sync_worker_exits(monkeypatch, serving):
    monkeypatch.setenv("QUERY_CONCURRENCY", "1")
    monkeypatch.setenv("QUERY_DEADLINE_SECONDS", "0.4")
    release = Event()
    worker_observed_stop = Event()

    async def exercise():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def slow_work(_question):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            try:
                check_deadline()
            except QueryDeadlineExceeded:
                worker_observed_stop.set()
                raise
            raise AssertionError("Worker did not observe deadline")

        serving.side_effect = slow_work
        async with main.app.router.lifespan_context(main.app), client_context() as http:
            pending = asyncio.create_task(
                http.post("/query", json={"question": "control"})
            )
            try:
                await asyncio.wait_for(started.wait(), 3)
                while_running = await http.post("/query", json={"question": "blocked"})
                assert while_running.status_code == 503
                assert while_running.headers["retry-after"] == "1"
                timed_out = await pending
                assert timed_out.status_code == 504
                assert len(main.app.state.query_workers) == 1
                after_timeout = await http.post(
                    "/query", json={"question": "still blocked"}
                )
                assert after_timeout.status_code == 503
                serving.assert_called_once()
            finally:
                release.set()
                await asyncio.gather(
                    *main.app.state.query_workers, return_exceptions=True
                )
            assert not main.app.state.query_workers
        assert worker_observed_stop.is_set()

    asyncio.run(exercise())
