import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from groq import DefaultHttpxClient
from httpx import TimeoutException
from httpx2 import TimeoutException as Httpx2TimeoutException
from langchain_core.exceptions import OutputParserException
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_core.runnables.config import merge_configs
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.models.plan import Classification, QueryType
from app.observability.tracing import HTTP_HOOKS, is_configured, provider_attempt

GEMINI_MODEL = "gemini-3.5-flash"
GROQ_MODELS = frozenset({"openai/gpt-oss-120b", "openai/gpt-oss-20b"})
REQUEST_TIMEOUT = 12.0
TIMEOUT_ERRORS = (TimeoutError, TimeoutException, Httpx2TimeoutException)
LOGGER = logging.getLogger(__name__)
Provider = Literal["gemini", "groq"]


class ClassificationError(RuntimeError):
    pass


class ProviderError(ClassificationError):
    def __init__(
        self, provider: str, reason: str, operation: str = "classification"
    ) -> None:
        self.provider = provider
        self.reason = reason
        super().__init__(f"{provider} {operation} failed ({reason}).")


@dataclass(frozen=True)
class RoutedClassification:
    query_type: QueryType
    provider: str


@dataclass(frozen=True)
class RoutedOutput[Output: BaseModel]:
    value: Output
    provider: str


def _provider_runnable[Output: BaseModel](
    provider: str,
    model: str,
    structured: Runnable,
    schema: type[Output],
    operation: str,
    accept: Callable[[Output], bool] | None,
    *,
    is_fallback: bool = False,
) -> Runnable[PromptValue, RoutedOutput[Output]]:
    def invoke(prompt: PromptValue, config: RunnableConfig) -> RoutedOutput[Output]:
        if is_fallback:
            LOGGER.info(f"{operation}_fallback", extra={"provider": provider})

        with provider_attempt(provider, model, operation, is_fallback) as (
            span,
            metrics,
        ):
            try:
                attempt_config = (
                    merge_configs(config, {"callbacks": [metrics]})
                    if metrics
                    else config
                )
                result = structured.invoke(prompt, config=attempt_config)
                if isinstance(result, schema):
                    result = schema.model_validate(
                        result, context=config.get("configurable")
                    )
                    if accept is None or accept(result):
                        return RoutedOutput(result, provider)
                reason = "invalid_output"
            except (OutputParserException, ValidationError):
                reason = "invalid_output"
            except Exception as error:
                cause = error.__cause__
                status = (
                    getattr(error, "status_code", None)
                    or getattr(error, "code", None)
                    or getattr(cause, "code", None)
                )
                if isinstance(error, TIMEOUT_ERRORS) or isinstance(
                    cause, TIMEOUT_ERRORS
                ):
                    reason = "timeout"
                elif status == 429:
                    reason = "rate_limit"
                else:
                    reason = "provider_error"
                if type(status) is int and 400 <= status < 600:
                    span.metadata["http_error_status"] = status
            span.failure = reason

        LOGGER.warning(
            f"{operation}_provider_failed",
            extra={"provider": provider, "reason": reason},
        )
        raise ProviderError(provider, reason, operation)

    return RunnableLambda(invoke)


def build_structured_router[Output: BaseModel](
    settings: Settings,
    schema: type[Output],
    *,
    operation: Literal["classification", "planning", "generation"],
    accept: Callable[[Output], bool] | None = None,
    groq_only: bool = False,
    max_output_tokens: int = 256,
    provider: Provider | None = None,
) -> Runnable[PromptValue, RoutedOutput[Output]]:
    if provider is not None:
        groq_only = provider == "groq"
    if not groq_only and (
        settings.gemini_api_key is None
        or not settings.gemini_api_key.get_secret_value().strip()
    ):
        feature = {
            "classification": "query classifier",
            "planning": "retrieval planner",
            "generation": "answer generator",
        }[operation]
        raise ClassificationError(f"Set GEMINI_API_KEY to use the {feature}.")

    groq_enabled = (
        provider != "gemini"
        and settings.groq_api_key is not None
        and bool(settings.groq_api_key.get_secret_value().strip())
        and bool(settings.groq_model)
    )
    if groq_only and not groq_enabled:
        raise ClassificationError(
            "Set GROQ_API_KEY and GROQ_MODEL to use Groq-only planning."
        )
    if groq_enabled and settings.groq_model not in GROQ_MODELS:
        raise ClassificationError(
            "GROQ_MODEL must be an explicitly supported fallback model."
        )

    try:
        instrument_http = provider is not None or is_configured(settings)
        if groq_enabled:
            groq = ChatGroq(
                model=settings.groq_model,
                api_key=settings.groq_api_key,
                temperature=0.0,
                reasoning_effort="low",
                max_tokens=max_output_tokens,
                timeout=REQUEST_TIMEOUT,
                max_retries=1,
                http_client=DefaultHttpxClient(event_hooks=HTTP_HOOKS)
                if instrument_http
                else None,
            ).with_structured_output(schema, method="json_schema", strict=True)
            groq_route = _provider_runnable(
                "groq",
                settings.groq_model,
                groq,
                schema,
                operation,
                accept,
                is_fallback=not groq_only,
            )
            if groq_only:
                return groq_route

        gemini = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            api_key=settings.gemini_api_key,
            vertexai=False,
            temperature=0.0,
            thinking_level="minimal",
            max_output_tokens=max_output_tokens,
            timeout=REQUEST_TIMEOUT,
            max_retries=2,
            client_args={"event_hooks": HTTP_HOOKS} if instrument_http else None,
        ).with_structured_output(schema, method="json_schema")
        primary = _provider_runnable(
            "gemini", GEMINI_MODEL, gemini, schema, operation, accept
        )
        if groq_enabled:
            return primary.with_fallbacks(
                [groq_route], exceptions_to_handle=(ProviderError,)
            )
        return primary
    except Exception:
        pass
    raise ClassificationError(f"Could not configure the {operation} providers.")


def build_router(
    settings: Settings, *, provider: Provider | None = None
) -> Runnable[PromptValue, RoutedClassification]:
    return build_structured_router(
        settings, Classification, operation="classification", provider=provider
    ) | RunnableLambda(
        lambda output: RoutedClassification(output.value.query_type, output.provider)
    )
