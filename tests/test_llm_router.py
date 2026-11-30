import logging
from unittest.mock import Mock

import pytest
from httpx import ConnectTimeout
from httpx2 import ReadTimeout
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompt_values import StringPromptValue
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr

from app.config import Settings
from app.llm import llm_router as router
from app.models.plan import Classification, QueryType

PROMPT = StringPromptValue(text="classifier input")


@pytest.fixture
def providers(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    gemini = Mock(name="gemini")
    groq = Mock(name="groq")
    for provider in (gemini, groq):
        provider.return_value.with_structured_output.return_value = RunnableLambda(
            Mock(return_value=Classification(query_type=QueryType.POLICY))
        )
    monkeypatch.setattr(router, "ChatGoogleGenerativeAI", gemini)
    monkeypatch.setattr(router, "ChatGroq", groq)
    return gemini, groq


@pytest.fixture
def settings() -> Settings:
    return Settings(
        gemini_api_key=SecretStr("gemini-unit-secret"),
        groq_api_key=SecretStr("groq-unit-secret"),
        groq_model="openai/gpt-oss-120b",
    )


def test_primary_success_configures_native_schema_before_fallback(
    providers: tuple[Mock, Mock], settings: Settings
) -> None:
    gemini, groq = providers

    result = router.build_router(settings).invoke(PROMPT)

    assert result == router.RoutedClassification(QueryType.POLICY, "gemini")
    gemini.return_value.with_structured_output.assert_called_once_with(
        Classification, method="json_schema"
    )
    groq.return_value.with_structured_output.assert_called_once_with(
        Classification, method="json_schema", strict=True
    )
    groq.return_value.with_structured_output.return_value.func.assert_not_called()
    assert gemini.call_args.kwargs["model"] == "gemini-3.5-flash"
    assert gemini.call_args.kwargs["vertexai"] is False
    assert groq.call_args.kwargs["model"] == "openai/gpt-oss-120b"
    for provider in providers:
        kwargs = provider.call_args.kwargs
        assert isinstance(kwargs["api_key"], SecretStr)
        assert kwargs["timeout"] == 12.0
        assert kwargs["max_retries"] in (1, 2)
        assert "unit-secret" not in repr(kwargs)


@pytest.mark.parametrize("missing_field", ["groq_api_key", "groq_model"])
def test_no_configured_groq_keeps_gemini_available(
    providers: tuple[Mock, Mock], settings: Settings, missing_field: str
) -> None:
    settings = settings.model_copy(update={missing_field: None})
    assert router.build_router(settings).invoke(PROMPT).provider == "gemini"
    providers[1].assert_not_called()


def test_missing_primary_key_constructs_no_clients(
    providers: tuple[Mock, Mock],
) -> None:
    with pytest.raises(router.ClassificationError, match="Set GEMINI_API_KEY"):
        router.build_router(Settings())
    for provider in providers:
        provider.assert_not_called()


def test_unapproved_model_is_rejected_without_substitution(
    providers: tuple[Mock, Mock], settings: Settings
) -> None:
    settings = settings.model_copy(update={"groq_model": "llama-3.3-70b-versatile"})
    with pytest.raises(router.ClassificationError, match="GROQ_MODEL"):
        router.build_router(settings)
    providers[1].assert_not_called()


@pytest.mark.parametrize("timeout_type", [ConnectTimeout, ReadTimeout])
def test_primary_timeout_activates_fallback(
    providers: tuple[Mock, Mock],
    settings: Settings,
    caplog: pytest.LogCaptureFixture,
    timeout_type: type[Exception],
) -> None:
    gemini, groq = providers
    gemini.return_value.with_structured_output.return_value.func.side_effect = (
        timeout_type("gemini-unit-secret")
    )
    groq.return_value.with_structured_output.return_value.func.return_value = (
        Classification(query_type=QueryType.DEADLINE)
    )

    with caplog.at_level(logging.INFO):
        result = router.build_router(settings).invoke(PROMPT)

    assert result == router.RoutedClassification(QueryType.DEADLINE, "groq")
    assert any(record.msg == "classification_fallback" for record in caplog.records)
    assert any(
        getattr(record, "reason", None) == "timeout" for record in caplog.records
    )
    assert "gemini-unit-secret" not in caplog.text


@pytest.mark.parametrize(
    "invalid",
    [None, '{"query_type": "custom"}', '{"query_type": "policy", "extra": 1}'],
)
def test_invalid_structured_output_activates_fallback(
    providers: tuple[Mock, Mock],
    settings: Settings,
    caplog: pytest.LogCaptureFixture,
    invalid: str | None,
) -> None:
    parser = PydanticOutputParser(pydantic_object=Classification)
    providers[0].return_value.with_structured_output.return_value = RunnableLambda(
        (lambda _: None) if invalid is None else (lambda _: parser.invoke(invalid))
    )

    assert router.build_router(settings).invoke(PROMPT).provider == "groq"
    assert any(
        getattr(record, "reason", None) == "invalid_output" for record in caplog.records
    )


def test_both_providers_failing_raise_safe_error(
    providers: tuple[Mock, Mock], settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    class RateLimitError(RuntimeError):
        status_code = 429

    providers[
        0
    ].return_value.with_structured_output.return_value.func.side_effect = (
        RateLimitError("gemini-unit-secret")
    )
    providers[
        1
    ].return_value.with_structured_output.return_value.func.side_effect = RuntimeError(
        "groq-unit-secret"
    )

    with pytest.raises(router.ProviderError, match="rate_limit") as exc:
        router.build_router(settings).invoke(PROMPT)

    assert exc.value.provider == "gemini"
    records = [
        record
        for record in caplog.records
        if record.msg == "classification_provider_failed"
    ]
    assert [(record.provider, record.reason) for record in records] == [
        ("gemini", "rate_limit"),
        ("groq", "provider_error"),
    ]
    assert "unit-secret" not in caplog.text
    assert "unit-secret" not in str(exc.value)
