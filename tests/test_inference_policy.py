import json
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.documents import Document
from langchain_core.prompt_values import StringPromptValue
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from app import request_limits
from app.config import InferenceProfile, Settings
from app.llm import generator, llm_router
from app.models.plan import Classification
from app.request_limits import QueryBudget, QueryDeadlineExceeded, query_budget


def profile(**overrides) -> InferenceProfile:
    values = {
        "inference_provider": "groq",
        "groq_model": "openai/gpt-oss-120b",
        "groq_api_key": "fixture",
        "inference_retries": 1,
    }
    selected = Settings(**(values | overrides)).inference_profile()
    assert selected is not None
    return selected


@pytest.mark.parametrize(
    "overrides",
    [
        {"inference_fallback_provider": "gemini"},
        {"inference_fallback_provider": "groq"},
        {"groq_model": "unsupported"},
        {"groq_api_key": None},
        {"planner_groq_only": True},
    ],
)
def test_invalid_profiles_are_rejected(overrides):
    with pytest.raises(ValidationError):
        profile(**overrides)


def test_no_unapproved_provider_and_original_generation_payload(monkeypatch):
    gemini = Mock()

    def generate(prompt):
        content = json.loads(prompt.to_messages()[-1].content)
        assert content["question"] == "Local test question"
        (excerpt,) = content["excerpts"]
        assert excerpt == {
            "citation_id": "S1",
            "source": "asvs",
            "file": "example.md",
            "section_title": "Setting",
            "chunk_id": "point-1",
            "text": "Fixture excerpt",
        }
        return generator.AnswerDraft(
            answer="Evidence", citation_ids=["S1"], insufficient_context=False
        )

    groq = Mock()
    groq.return_value.with_structured_output.return_value = RunnableLambda(generate)
    monkeypatch.setattr(llm_router, "ChatGroq", groq)
    monkeypatch.setattr(llm_router, "ChatGoogleGenerativeAI", gemini)
    token = query_budget.set(QueryBudget(request_limits.monotonic() + 5, profile()))
    try:
        document = Document(
            page_content="Fixture excerpt",
            metadata={
                "source": "asvs",
                "file": "example.md",
                "section_title": "Setting",
                "chunk_id": "point-1",
            },
        )
        answer, _ = generator.generate_answer("Local test question", [document])
    finally:
        query_budget.reset(token)
        generator._generation_chain.cache_clear()
    assert answer == "Evidence [S1]"
    gemini.assert_not_called()
    assert groq.call_args.kwargs["base_url"] == "https://api.groq.com"
    assert groq.call_args.kwargs["max_retries"] == 0


def test_permanent_validation_failure_does_not_retry_or_fallback(monkeypatch):
    groq, gemini = Mock(), Mock()
    call = Mock(return_value={"query_type": "invalid"})
    secondary_call = Mock(return_value=Classification(query_type="definition"))
    groq.return_value.with_structured_output.return_value = RunnableLambda(
        lambda prompt: call(prompt)
    )
    gemini.return_value.with_structured_output.return_value = RunnableLambda(
        lambda prompt: secondary_call(prompt)
    )
    monkeypatch.setattr(llm_router, "ChatGroq", groq)
    monkeypatch.setattr(llm_router, "ChatGoogleGenerativeAI", gemini)
    policy = profile(inference_fallback_provider="gemini", gemini_api_key="fixture")
    router = llm_router.build_router(policy)
    with pytest.raises(llm_router.ProviderError, match="invalid_output"):
        router.invoke(StringPromptValue(text="Fixture"))
    call.assert_called_once()
    secondary_call.assert_not_called()
    assert gemini.call_args.kwargs["max_retries"] == 1


def test_expired_budget_blocks_retry_and_fallback(monkeypatch):
    groq, gemini = Mock(), Mock()
    clock = Mock(return_value=1.0)
    monkeypatch.setattr(request_limits, "monotonic", clock)

    def timed_out(_prompt):
        clock.return_value = 3.0
        raise httpx.ConnectTimeout("private detail")

    primary = Mock(side_effect=timed_out)
    secondary = Mock()
    groq.return_value.with_structured_output.return_value = RunnableLambda(
        lambda prompt: primary(prompt)
    )
    gemini.return_value.with_structured_output.return_value = RunnableLambda(
        lambda prompt: secondary(prompt)
    )
    monkeypatch.setattr(llm_router, "ChatGroq", groq)
    monkeypatch.setattr(llm_router, "ChatGoogleGenerativeAI", gemini)
    policy = profile(inference_fallback_provider="gemini", gemini_api_key="fixture")
    token = query_budget.set(QueryBudget(2.0, policy))
    try:
        with pytest.raises(QueryDeadlineExceeded, match="deadline expired"):
            llm_router.build_router(policy).invoke(StringPromptValue(text="Fixture"))
    finally:
        query_budget.reset(token)
    primary.assert_called_once()
    secondary.assert_not_called()


def test_wire_timeout_is_clamped_and_unapproved_redirect_target_is_denied(monkeypatch):
    monkeypatch.setattr(request_limits, "monotonic", lambda: 40.0)
    token = query_budget.set(QueryBudget(41.0, profile()))
    normal = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
        extensions={"timeout": {"connect": 0.25, "read": 8.0}},
    )
    try:
        llm_router.constrain_provider_request(normal, host="api.groq.com", timeout=12)
        assert normal.extensions["timeout"] == {
            "connect": 0.25,
            "read": 1.0,
            "write": 1.0,
            "pool": 1.0,
        }
        with pytest.raises(llm_router.ProviderDestinationError):
            llm_router.constrain_provider_request(
                httpx.Request("POST", "https://alternate.example"),
                host="api.groq.com",
                timeout=12,
            )
    finally:
        query_budget.reset(token)
