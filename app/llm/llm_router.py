"""Research compatibility for classification, planning and legacy routing."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Literal

from groq import DefaultHttpxClient
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel

from app.config import GEMINI_MODEL, GROQ_MODELS, InferenceProfile, Provider, Settings
from app.llm.provider import (
    ProviderDestinationError as ProviderDestinationError,
)
from app.llm.provider import (
    ProviderError as ServingProviderError,
)
from app.llm.provider import (
    RoutedOutput as RoutedOutput,
)
from app.llm.provider import (
    TransientProviderError as ServingTransientProviderError,
)
from app.llm.provider import (
    configured_router,
    provider_runnable,
)
from app.llm.provider import (
    constrain_provider_request as constrain_provider_request,
)
from app.observability.tracing import HTTP_HOOKS

if TYPE_CHECKING:
    from app.models.plan import QueryType

REQUEST_TIMEOUT = 12.0
GEMINI_ATTEMPTS = 2
GROQ_RETRIES = 1


class ClassificationError(RuntimeError):
    pass


class ProviderError(ServingProviderError, ClassificationError):
    def __init__(self, provider: str, reason: str, operation: str = "classification"):
        super().__init__(provider, reason, operation)


class TransientProviderError(ProviderError, ServingTransientProviderError):
    pass


@dataclass(frozen=True)
class RoutedClassification:
    query_type: QueryType
    provider: str


_provider_runnable = partial(
    provider_runnable, errors=(ProviderError, TransientProviderError)
)


def build_structured_router[Output: BaseModel](
    settings: Settings | InferenceProfile,
    schema: type[Output],
    *,
    operation: Literal["classification", "planning", "generation"],
    accept: Callable[[Output], bool] | None = None,
    groq_only: bool = False,
    max_output_tokens: int = 256,
    provider: Provider | None = None,
    resources: AsyncExitStack | None = None,
) -> Runnable[PromptValue, RoutedOutput[Output]]:
    if isinstance(settings, InferenceProfile):
        return configured_router(
            settings,
            schema,
            operation,
            accept,
            max_output_tokens,
            resources,
            chat_factories=(ChatGroq, ChatGoogleGenerativeAI),
            attempt_factory=_provider_runnable,
        )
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
        if groq_enabled:
            groq = ChatGroq(
                model=settings.groq_model,
                api_key=settings.groq_api_key,
                temperature=0.0,
                reasoning_effort="low",
                max_tokens=max_output_tokens,
                timeout=REQUEST_TIMEOUT,
                max_retries=GROQ_RETRIES,
                http_client=DefaultHttpxClient(event_hooks=HTTP_HOOKS),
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
            max_retries=GEMINI_ATTEMPTS,
            client_args={"event_hooks": HTTP_HOOKS},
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
    settings: Settings | InferenceProfile, *, provider: Provider | None = None
) -> Runnable[PromptValue, RoutedClassification]:
    from app.models.plan import Classification

    return build_structured_router(
        settings, Classification, operation="classification", provider=provider
    ) | RunnableLambda(
        lambda output: RoutedClassification(output.value.query_type, output.provider)
    )
