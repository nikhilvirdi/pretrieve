import json
from unittest.mock import Mock

import pytest
from httpx import Response
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.prompt_values import StringPromptValue
from langchain_core.runnables import RunnableLambda
from redis.exceptions import ConnectionError

from app.cache import plan_cache
from app.llm.llm_router import GEMINI_MODEL, _provider_runnable
from app.models.plan import Classification, QueryType
from app.observability import tracing
from app.retriever.retriever import RetrievalError
from eval import report, run_eval
from eval.evidence_schema import ChunkManifest, Dataset
from eval.run_evidence import RunConfig, run


def request(response=None):
    tracing.HTTP_HOOKS["request"][0](None)
    if response is not None:
        tracing.HTTP_HOOKS["response"][0](response)


def test_retry_usage_and_fallback_ledger():
    def primary(prompt, config):
        request(Response(307, headers={"location": "/next"}))
        request(
            Response(
                503,
                json={
                    "usageMetadata": {
                        "promptTokenCount": 9,
                        "cachedContentTokenCount": 4,
                    }
                },
            )
        )
        request()  # No response reached the hook.
        request(
            Response(
                200,
                json={
                    "usageMetadata": {
                        "promptTokenCount": 10,
                        "toolUsePromptTokenCount": 3,
                        "candidatesTokenCount": 2,
                        "thoughtsTokenCount": 5,
                        "cachedContentTokenCount": 0,
                        "totalTokenCount": 20,
                    }
                },
            )
        )
        FakeMessagesListChatModel(
            responses=[
                AIMessage(
                    content="ignored",
                    usage_metadata={
                        "input_tokens": 999,
                        "output_tokens": 999,
                        "total_tokens": 1998,
                    },
                )
            ]
        ).invoke(prompt, config=config)
        return None  # An HTTP success with unusable structured output.

    def fallback(_):
        request(
            Response(
                200,
                json={
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    }
                },
            )
        )
        return Classification(query_type="policy")

    model = "openai/gpt-oss-120b"
    route = _provider_runnable(
        "gemini",
        GEMINI_MODEL,
        RunnableLambda(primary),
        Classification,
        "classification",
        None,
    ).with_fallbacks(
        [
            _provider_runnable(
                "groq",
                model,
                RunnableLambda(fallback),
                Classification,
                "classification",
                None,
                is_fallback=True,
            )
        ]
    )
    with tracing.capture_observations() as observations, tracing.query_trace(None):
        assert route.invoke(StringPromptValue(text="fixture")).provider == "groq"
    primary_call, fallback_call, root = observations
    assert root["metadata"]["fallback_used"] is True
    assert primary_call["failure"] == "invalid_output"
    assert primary_call["usage"] == {"input": 22, "output": 7, "total": 20}
    assert primary_call["metadata"]["cached_input_tokens"] == 4
    meta = primary_call["metadata"]
    assert (
        meta["http_attempt_count"],
        meta["redirect_count"],
        meta["retry_count"],
    ) == (4, 1, 2)
    assert [item["status"] for item in meta["http_attempts"]] == [
        "redirect",
        "http_error",
        "transport_error",
        "http_success",
    ]
    assert meta["usage_coverage"]["total"] == {"known": 1, "expected": 3}
    assert meta["usage_coverage"]["cost"] == {"known": 1, "expected": 3}
    assert meta["http_attempts"][3]["usage_source"] == "provider_response"
    assert fallback_call["metadata"]["retry_count"] == 0
    assert fallback_call["usage"]["total"] == 0
    assert fallback_call["cost"]["total"] == 0.0
    assert run_eval.token_counts([primary_call, fallback_call]) == (20, 2, 4020)
    usage, cost, missing_usage, missing_cost = report.token_cost(
        [primary_call, fallback_call]
    )
    assert (usage, missing_usage, missing_cost) == (20, 2, 2)
    assert cost == pytest.approx(90.6 / 1_000_000)


def test_unobserved_attempt_usage_is_unknown():
    with tracing.capture_observations() as observations:
        with tracing.provider_attempt("gemini", GEMINI_MODEL, "planning", False):
            pass
    (call,) = observations
    assert call["metadata"]["http_attempt_count"] is None
    assert call["metadata"]["retry_count"] is None
    assert run_eval.token_counts([call]) == (None, 1, 2000)
    assert report.token_cost([call]) == (None, None, 1, 1)


def test_failed_redis_read_retains_timing_and_lookup_outcome(monkeypatch):
    redis = Mock()
    redis.get.side_effect = ConnectionError("test")
    clock = iter((1.0, 1.004))
    monkeypatch.setattr(plan_cache, "perf_counter", lambda: next(clock))
    with tracing.capture_observations() as observed:
        with pytest.raises(plan_cache.PlanCacheError), tracing.observe("plan_cache"):
            plan_cache._read(redis, QueryType.POLICY)
    (cache,) = observed
    assert cache["failure"] == "PlanCacheError"
    assert cache["metadata"]["lookup_ms"] == 4.0
    assert cache["metadata"]["lookups"] == [{"latency_ms": 4.0, "outcome": "failure"}]


def test_bad_retrieval_metadata_marks_retrieval_failed(monkeypatch):
    monkeypatch.setattr(
        run_eval, "execute_plan", lambda *_: [Document(page_content="bad")]
    )
    result = run_eval.execute(run_eval.load_dataset()[0], "static", "groq", "unused")
    assert result["failure"] == {"stage": "retrieval", "category": "KeyError"}
    assert "retrieval" not in result
    retrieval, query = result["observations"]
    assert retrieval["type"] == "retriever"
    assert retrieval["failure"] == query["failure"] == "KeyError"


def test_retrieval_success_is_scored_even_if_generation_fails(monkeypatch):
    question = run_eval.load_dataset()[0]
    doc = Document(
        page_content="fixture",
        metadata={
            "source": "asvs",
            "file": "doc.md",
            "section_title": "Control",
            "chunk_id": str(question.relevant_chunks[0]),
        },
    )
    monkeypatch.setattr(run_eval, "execute_plan", lambda *_: [doc])
    monkeypatch.setattr(
        run_eval, "generate_answer", Mock(side_effect=ValueError("generation"))
    )
    result = run_eval.execute(question, "static", "groq", "unused")
    assert result["failure"]["stage"] == "generation"
    assert result["retrieval"]["at_5"]["mrr"] == 1.0
    result["job"] = {"system": "static", "phase": "cold", "rep": 0, "id": question.id}
    config = {
        "provider": "groq",
        "model": "fixture",
        "schedule": [result["job"]],
        "repetitions": 1,
        "instrumentation_version": 2,
    }
    lines = report.render_suite(
        {"config": config, "rows": [result]}, {question.id: question.expected_type}, []
    )
    assert "| Failed cold-pass requests | 1 | 0 | 0 |" in lines
    assert "| Requests with successful retrieval | 1 | 0 | 0 |" in lines


def test_evidence_runner_separates_failed_calls_from_empty_success():
    body = "a" * 64
    dataset = Dataset.model_validate(
        {
            "sources": {"asvs": "a" * 40},
            "evidence": {
                "E": {
                    "document": {
                        "source": "asvs",
                        "revision": "a" * 40,
                        "path": "rule.md",
                    },
                    "span": {"start": 0, "end": 1, "sha256": body},
                    "clauses": {
                        "C": {"start": 0, "end": 1, "sha256": body, "kind": "content"}
                    },
                }
            },
            "queries": {
                "Q": {
                    "question": "Fixture",
                    "split": "test",
                    "family": "F",
                    "groups": {
                        "G": {"role": "required", "alternatives": [{"content": ["C"]}]}
                    },
                }
            },
        }
    )
    config = RunConfig.model_validate(
        {
            "plan": {"doc_subset": ["asvs"], "top_k": 5, "search_mode": "similarity"},
            "split": "test",
            "cutoffs": [5],
            "repeats": 2,
            "collection_sha256": body,
        }
    )
    ranked = Mock(side_effect=[RetrievalError(), []])
    result = run(dataset, ChunkManifest(chunks={}), config, ranked, len)
    assert result["outcomes"] == {"succeeded": 1, "failed": 1}
    assert result["rows"][0]["ranked_chunks"] is None
    assert result["rows"][1]["ranked_chunks"] == []
    metrics = result["aggregate"]["5"]["metrics"]
    assert metrics["evidence_recall"] == {"mean": 0, "n": 1}
    assert result["failed_retrieval_latency"]["mean_ms"] >= 0
    all_failed = run(
        dataset,
        ChunkManifest(chunks={}),
        config,
        Mock(side_effect=RetrievalError()),
        len,
    )
    assert all_failed["aggregate"]["5"]["metrics"]["evidence_recall"] == {
        "mean": None,
        "n": 0,
    }
    assert all_failed["retrieval_latency"]["mean_ms"] is None


def test_report_reads_declared_fallback_models(tmp_path):
    path = tmp_path / "auto.json"
    job = {"rep": 0, "phase": "cold", "system": "static", "id": "fixture"}
    data = {
        "config": {
            "dataset_sha256": run_eval.file_hash(run_eval.DATASET),
            "provider": "auto",
            "model": GEMINI_MODEL,
            "schedule": [job],
            "provider_models": {"gemini": GEMINI_MODEL, "groq": "openai/gpt-oss-120b"},
        },
        "rows": [
            {
                "job": job,
                "observations": [
                    {
                        "type": "generation",
                        "model": "openai/gpt-oss-120b",
                        "metadata": {"provider": "groq"},
                    },
                ],
            }
        ],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    assert report.read_results(path) == data
