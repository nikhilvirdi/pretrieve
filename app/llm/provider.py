from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from functools import partial

from google.genai.errors import APIError as GeminiAPIError
from groq import APIConnectionError, DefaultAsyncHttpxClient, DefaultHttpxClient
from groq import APIError as GroqAPIError
from httpx import HTTPError, HTTPStatusError, TimeoutException, TransportError
from httpx2 import HTTPError as Httpx2HTTPError
from httpx2 import HTTPStatusError as Httpx2HTTPStatusError
from httpx2 import TimeoutException as Httpx2TimeoutException
from httpx2 import TransportError as Httpx2TransportError
from langchain_core.exceptions import OutputParserException
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_core.runnables.config import merge_configs
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError

from app.http_encoding import ACCEPT_ENCODING, uses_zstandard
from app.observability.tracing import HTTP_HOOKS, provider_attempt
from app.request_limits import QueryDeadlineExceeded, bounded_timeout, check_deadline
from app.serving_config import InferenceEndpoint, InferenceProfile

TIMEOUT_ERRORS = (TimeoutError, TimeoutException, Httpx2TimeoutException)
CONNECTION_ERRORS = (APIConnectionError, TransportError, Httpx2TransportError)
TRANSIENT_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
LOGGER = logging.getLogger(__name__)


class ProviderDestinationError(RuntimeError):
    pass


class ProviderEncodingError(RuntimeError):
    pass


UPSTREAM_ERRORS = (
    *TIMEOUT_ERRORS,
    GroqAPIError,
    GeminiAPIError,
    HTTPError,
    Httpx2HTTPError,
    ChatGoogleGenerativeAIError,
    ProviderDestinationError,
    ProviderEncodingError,
)


def _http_status(error: BaseException | None) -> int | None:
    if isinstance(error, (HTTPStatusError, Httpx2HTTPStatusError)):
        return error.response.status_code
    for field in ("status_code", "code"):
        value = getattr(error, field, None)
        if type(value) is int and 400 <= value < 600:
            return value
    return None


def _validation_failure(error: Exception) -> str:
    for cause in (error, error.__cause__):
        if isinstance(cause, ValidationError) and any(
            issue["type"] == "unavailable_citation"
            for issue in cause.errors(
                include_input=False, include_context=False, include_url=False
            )
        ):
            return "invalid_citation"
    return "invalid_output"


class ProviderError(RuntimeError):
    def __init__(
        self, provider: str, reason: str, operation: str = "generation"
    ) -> None:
        self.provider = provider
        self.reason = reason
        super().__init__(f"{provider} {operation} failed ({reason}).")


class TransientProviderError(ProviderError):
    pass


@dataclass(frozen=True)
class RoutedOutput[Output: BaseModel]:
    value: Output
    provider: str


def provider_runnable[Output: BaseModel](
    provider: str,
    model: str,
    structured: Runnable,
    schema: type[Output],
    operation: str,
    accept: Callable[[Output], bool] | None,
    *,
    is_fallback: bool = False,
    retries: int = 0,
    strict_errors: bool = False,
    errors: tuple[type[ProviderError], type[TransientProviderError]] = (
        ProviderError,
        TransientProviderError,
    ),
) -> Runnable[PromptValue, RoutedOutput[Output]]:
    def attempt(prompt: PromptValue, config: RunnableConfig) -> RoutedOutput[Output]:
        check_deadline()
        transient = False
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
                check_deadline()
                if isinstance(result, schema):
                    result = schema.model_validate(
                        result, context=config.get("configurable")
                    )
                    if accept is None or accept(result):
                        return RoutedOutput(result, provider)
                reason = "invalid_output"
            except (OutputParserException, ValidationError) as error:
                reason = (
                    _validation_failure(error) if strict_errors else "invalid_output"
                )
            except QueryDeadlineExceeded:
                raise
            except Exception as error:
                check_deadline()
                causes = (error, error.__cause__)
                status = _http_status(error) or _http_status(error.__cause__)
                if (
                    strict_errors
                    and status is None
                    and not any(isinstance(exc, UPSTREAM_ERRORS) for exc in causes)
                ):
                    raise
                if any(isinstance(exc, ProviderDestinationError) for exc in causes):
                    reason = "destination_rejected"
                elif any(isinstance(exc, ProviderEncodingError) for exc in causes):
                    reason = "invalid_output"
                elif strict_errors and status in (401, 403):
                    reason = "authentication_failed"
                elif any(isinstance(exc, TIMEOUT_ERRORS) for exc in causes) or (
                    strict_errors and status in (408, 504)
                ):
                    reason = "timeout"
                    transient = True
                elif status == 429:
                    reason = "rate_limit"
                    transient = True
                else:
                    reason = "provider_error"
                    transient = status in TRANSIENT_STATUSES or any(
                        isinstance(exc, CONNECTION_ERRORS) for exc in causes
                    )
                if status is not None and 400 <= status < 600:
                    span.metadata["http_error_status"] = status
            span.failure = reason

        LOGGER.warning(
            f"{operation}_provider_failed",
            extra={"provider": provider, "reason": reason},
        )
        failure = errors[1] if transient else errors[0]
        raise failure(provider, reason, operation)

    def invoke(prompt: PromptValue, config: RunnableConfig) -> RoutedOutput[Output]:
        if is_fallback:
            LOGGER.info(f"{operation}_fallback", extra={"provider": provider})
        for _ in range(retries):
            try:
                return attempt(prompt, config)
            except TransientProviderError as error:
                if error.reason == "rate_limit":
                    raise
        return attempt(prompt, config)

    return RunnableLambda(invoke)


def constrain_provider_request(request, *, host: str, timeout: float) -> None:
    """Apply the remaining deadline at every wire attempt, before sending a body."""
    remaining = bounded_timeout(timeout)
    url = request.url
    if (
        url.scheme != "https"
        or url.host != host
        or url.port not in (None, 443)
        or url.userinfo
    ):
        raise ProviderDestinationError("The inference destination is not approved.")
    request.headers["Accept-Encoding"] = ACCEPT_ENCODING
    previous = request.extensions.get("timeout", {})
    request.extensions["timeout"] = {
        name: min(value, remaining)
        if (value := previous.get(name)) is not None
        else remaining
        for name in ("connect", "read", "write", "pool")
    }


def reject_zstandard_response(response) -> None:
    if uses_zstandard(response.headers.get("content-encoding", "")):
        raise ProviderEncodingError(
            "The inference response uses an unsupported encoding."
        )


def configured_router[Output: BaseModel](
    profile: InferenceProfile,
    schema: type[Output],
    operation: str,
    accept: Callable[[Output], bool] | None,
    max_output_tokens: int,
    resources: AsyncExitStack | None,
    *,
    chat_factories: tuple[Callable, Callable] | None = None,
    attempt_factory: Callable = provider_runnable,
) -> Runnable[PromptValue, RoutedOutput[Output]]:
    groq_chat, gemini_chat = chat_factories or (ChatGroq, ChatGoogleGenerativeAI)

    def route(endpoint: InferenceEndpoint, *, fallback: bool = False):
        host = (
            "api.groq.com"
            if endpoint.provider == "groq"
            else "generativelanguage.googleapis.com"
        )
        hooks = HTTP_HOOKS | {
            "request": [
                partial(constrain_provider_request, host=host, timeout=profile.timeout),
                *HTTP_HOOKS["request"],
            ],
            # Usage collection can read the body, so check encoding first.
            "response": [reject_zstandard_response, *HTTP_HOOKS["response"]],
        }
        options = {"event_hooks": hooks, "follow_redirects": False, "trust_env": False}
        if endpoint.provider == "groq":
            client = DefaultHttpxClient(**options)
            async_options = {}
            if resources is not None:
                resources.callback(client.close)

                async def constrain_async(request) -> None:
                    constrain_provider_request(
                        request, host=host, timeout=profile.timeout
                    )

                async def reject_zstandard_async(response) -> None:
                    reject_zstandard_response(response)

                async_client = DefaultAsyncHttpxClient(
                    follow_redirects=False,
                    trust_env=False,
                    event_hooks={
                        "request": [constrain_async],
                        "response": [reject_zstandard_async],
                    },
                )
                resources.push_async_callback(async_client.aclose)
                async_options["http_async_client"] = async_client
            chat = groq_chat(
                model=endpoint.model,
                api_key=endpoint.key,
                # The Groq SDK adds the OpenAI API prefix to its resource paths.
                base_url=f"https://{host}",
                temperature=0.0,
                reasoning_effort="low",
                max_tokens=max_output_tokens,
                timeout=profile.timeout,
                max_retries=0,
                http_client=client,
                **async_options,
            )
            structured = chat.with_structured_output(
                schema, method="json_schema", strict=True
            )
        else:
            chat = gemini_chat(
                model=endpoint.model,
                api_key=endpoint.key,
                base_url=f"https://{host}",
                vertexai=False,
                temperature=0.0,
                thinking_level="minimal",
                max_output_tokens=max_output_tokens,
                timeout=profile.timeout,
                max_retries=1,
                client_args=options,
            )
            if resources is not None:
                resources.push_async_callback(chat.aclose)
            structured = chat.with_structured_output(schema, method="json_schema")
        return attempt_factory(
            endpoint.provider,
            endpoint.model,
            structured,
            schema,
            operation,
            accept,
            is_fallback=fallback,
            retries=profile.retries,
            strict_errors=resources is not None,
        )

    primary = route(profile.primary)
    if profile.fallback is None:
        return primary
    return primary.with_fallbacks(
        [route(profile.fallback, fallback=True)],
        exceptions_to_handle=(TransientProviderError,),
    )
