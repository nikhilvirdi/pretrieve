import logging
from base64 import b64encode
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter
from typing import Literal

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langfuse import Langfuse
from opentelemetry.context import Context, attach, detach
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.util.instrumentation import InstrumentationScope

from app.config import Settings

LOGGER = logging.getLogger(__name__)
MARKER = "langfuse.observation.metadata.instrumentation"
PRICES = {
    "gemini-3.5-flash": (1.50, 0.15, 9.00),
    "openai/gpt-oss-120b": (0.15, 0.075, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.037, 0.30),
}
_client: ContextVar[Langfuse | None] = ContextVar("langfuse_client", default=None)


class _MetadataExporter(OTLPSpanExporter):
    def export(self, spans: Sequence[ReadableSpan]):
        # The SDK uses the public key for routing in-process. Strip it from OTLP data.
        return super().export(
            [
                ReadableSpan(
                    name=span.name,
                    context=span.context,
                    parent=span.parent,
                    resource=span.resource,
                    attributes=span.attributes,
                    status=span.status,
                    kind=span.kind,
                    start_time=span.start_time,
                    end_time=span.end_time,
                    instrumentation_scope=InstrumentationScope("pretrieve"),
                )
                for span in spans
            ]
        )


def is_configured(settings: Settings) -> bool:
    return (
        settings.langfuse_tracing_enabled
        and settings.langfuse_host.scheme == "https"
        and bool(
            settings.langfuse_public_key
            and settings.langfuse_public_key.get_secret_value().strip()
        )
        and bool(
            settings.langfuse_secret_key
            and settings.langfuse_secret_key.get_secret_value().strip()
        )
    )


def create_client(settings: Settings) -> Langfuse | None:
    if not is_configured(settings):
        return None
    try:
        public_key = settings.langfuse_public_key.get_secret_value()
        secret_key = settings.langfuse_secret_key.get_secret_value()
        url = str(settings.langfuse_host).rstrip("/")
        auth = b64encode(f"{public_key}:{secret_key}".encode()).decode("ascii")
        exporter = _MetadataExporter(
            endpoint=f"{url}/api/public/otel/v1/traces",
            headers={
                "Authorization": f"Basic {auth}",
                "x-langfuse-ingestion-version": "4",
            },
            timeout=5,
        )
        return Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=url,
            tracer_provider=TracerProvider(
                resource=Resource({"service.name": "pretrieve"})
            ),
            should_export_span=lambda span: (
                (span.attributes or {}).get(MARKER) == '"pretrieve"'
            ),
            span_exporter=exporter,
            flush_interval=2,
        )
    except Exception:
        LOGGER.warning("tracing_setup_failed")
        return None


def flush(client: Langfuse) -> None:
    try:
        client.flush()
    except Exception:
        LOGGER.warning("tracing_flush_failed")


@dataclass
class Observation:
    metadata: dict = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)
    cost: dict[str, float] = field(default_factory=dict)
    failure: str | None = None
    trace_id: str | None = None


_root: ContextVar[Observation | None] = ContextVar("query_trace", default=None)
_current: ContextVar[Observation | None] = ContextVar("observation", default=None)
_capture: ContextVar[list[dict] | None] = ContextVar(
    "observation_capture", default=None
)


@contextmanager
def capture_observations() -> Iterator[list[dict]]:
    observations: list[dict] = []
    token = _capture.set(observations)
    try:
        yield observations
    finally:
        _capture.reset(token)


@contextmanager
def observe(
    name: str,
    *,
    as_type: Literal["span", "generation", "retriever"] = "span",
    model: str | None = None,
) -> Iterator[Observation]:
    observation = Observation()
    client = _client.get()
    captured = _capture.get()
    if client is None and captured is None:
        yield observation
        return

    started = perf_counter()
    manager = None
    span = None
    if client is not None:
        try:
            manager = client.start_as_current_observation(
                name=name,
                as_type=as_type,
                model=model,
                metadata={"instrumentation": "pretrieve"},
            )
            span = manager.__enter__()
            observation.trace_id = span.trace_id
        except Exception:
            LOGGER.warning("observation_start_failed")
            manager = None

    token = _current.set(observation)
    try:
        yield observation
    except BaseException as error:
        if observation.failure is None:
            observation.failure = type(error).__name__
        raise
    finally:
        _current.reset(token)
        observation.metadata["latency_ms"] = round((perf_counter() - started) * 1000, 2)
        observation.metadata["status"] = "failure" if observation.failure else "success"
        if captured is not None:
            captured.append(
                {
                    "name": name,
                    "type": as_type,
                    "model": model,
                    "failure": observation.failure,
                    "metadata": observation.metadata,
                    "usage": observation.usage,
                    "cost": observation.cost,
                }
            )
        if span is not None:
            try:
                span.update(
                    metadata=observation.metadata,
                    usage_details=observation.usage or None,
                    cost_details=observation.cost or None,
                    level="ERROR" if observation.failure else None,
                    status_message=observation.failure,
                )
            except Exception:
                LOGGER.warning("observation_update_failed")
        if manager is not None:
            try:
                # Never hand OpenTelemetry an exception or traceback from application code.
                manager.__exit__(None, None, None)
            except Exception:
                LOGGER.warning("observation_finish_failed")


@contextmanager
def query_trace(client: Langfuse | None) -> Iterator[Observation]:
    token = _client.set(client)
    context = attach(Context()) if client is not None else None
    try:
        with observe("query") as root:
            root_token = _root.set(root)
            root.metadata["fallback_used"] = False
            try:
                yield root
            finally:
                _root.reset(root_token)
                if root.trace_id:
                    LOGGER.info("query_trace", extra={"trace_id": root.trace_id})
    finally:
        if context is not None:
            detach(context)
        _client.reset(token)


def record_query(**metadata) -> None:
    if (root := _root.get()) is not None:
        root.metadata.update(metadata)


def record_cache_lookup(duration_ms: float) -> None:
    if (cache := _current.get()) is not None:
        cache.metadata["lookup_ms"] = round(
            cache.metadata.get("lookup_ms", 0) + duration_ms, 2
        )


def _usage(values, names: tuple[str, str, str, str]) -> dict[str, int]:
    if not isinstance(values, dict):
        return {}
    return {
        key: values[name]
        for key, name in zip(
            ("input", "output", "total", "cached_input"), names, strict=True
        )
        if type(values.get(name)) is int and values[name] >= 0
    }


class ProviderMetrics(BaseCallbackHandler):
    def __init__(self, provider: str) -> None:
        self.provider = provider
        self.usage: dict[str, int] = {}
        self.attempts: list[dict] = []
        self.started: float | None = None

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        if not response.generations or not response.generations[0]:
            return
        result = response.generations[0][0]
        if isinstance(result, ChatGeneration) and isinstance(result.message, AIMessage):
            values = result.message.usage_metadata or {}
            self.usage = _usage(
                values, ("input_tokens", "output_tokens", "total_tokens", "unused")
            )
            cache_read = (values.get("input_token_details") or {}).get("cache_read")
            if type(cache_read) is int and cache_read >= 0:
                self.usage["cached_input"] = cache_read

    def end_http_attempt(self, status: int | None = None, usage=None) -> None:
        if self.started is None:
            return
        attempt = {"duration_ms": round((perf_counter() - self.started) * 1000, 2)}
        if status is None:
            attempt["status"] = "transport_error"
        else:
            attempt["http_status"] = status
        if usage:
            attempt["usage"] = usage
        self.attempts.append(attempt)
        self.started = None

    def summarize(self, observation: Observation, model: str) -> None:
        self.end_http_attempt()
        if self.attempts:
            redirects = sum(
                300 <= attempt.get("http_status", 0) < 400
                for attempt in self.attempts[:-1]
            )
            observation.metadata.update(
                http_attempts=self.attempts,
                retry_count=len(self.attempts) - 1 - redirects,
            )
        usage = self.usage.copy()
        for attempt in self.attempts:
            for key, count in attempt.get("usage", {}).items():
                usage[key] = usage.get(key, 0) + count

        observation.metadata["usage_available"] = bool(usage)
        if not usage:
            return
        if "cached_input" in usage:
            observation.metadata["cached_input_tokens"] = usage.pop("cached_input")
        observation.usage = usage
        price = PRICES.get(model)
        if price and "input" in usage and "output" in usage:
            cached = min(
                observation.metadata.get("cached_input_tokens", 0), usage["input"]
            )
            input_cost = (
                (usage["input"] - cached) * price[0] + cached * price[1]
            ) / 1_000_000
            output_cost = usage["output"] * price[2] / 1_000_000
            observation.cost = {
                "input": input_cost,
                "output": output_cost,
                "total": input_cost + output_cost,
            }
            observation.metadata["cost_kind"] = "estimated_list_price_usd"


_provider: ContextVar[ProviderMetrics | None] = ContextVar(
    "provider_metrics", default=None
)


def _request_started(_request) -> None:
    if (metrics := _provider.get()) is not None:
        metrics.end_http_attempt()
        metrics.started = perf_counter()


def _response_received(response) -> None:
    if (metrics := _provider.get()) is not None:
        usage = {}
        if response.status_code >= 400:
            try:
                response.read()
                data = response.json()
                if metrics.provider == "gemini":
                    usage = _usage(
                        data.get("usageMetadata"),
                        (
                            "promptTokenCount",
                            "candidatesTokenCount",
                            "totalTokenCount",
                            "cachedContentTokenCount",
                        ),
                    )
                    thoughts = (data.get("usageMetadata") or {}).get(
                        "thoughtsTokenCount"
                    )
                    if type(thoughts) is int and thoughts >= 0:
                        usage["output"] = usage.get("output", 0) + thoughts
                else:
                    usage = _usage(
                        data.get("usage"),
                        (
                            "prompt_tokens",
                            "completion_tokens",
                            "total_tokens",
                            "unused",
                        ),
                    )
            except Exception:
                pass
        metrics.end_http_attempt(response.status_code, usage)


HTTP_HOOKS = {"request": [_request_started], "response": [_response_received]}


@contextmanager
def provider_attempt(
    provider: str, model: str, operation: str, is_fallback: bool
) -> Iterator[tuple[Observation, ProviderMetrics | None]]:
    if _client.get() is None and _capture.get() is None:
        yield Observation(), None
        return
    if is_fallback:
        record_query(fallback_used=True)
    with observe(provider, as_type="generation", model=model) as observation:
        observation.metadata.update(
            provider=provider, operation=operation, fallback=is_fallback
        )
        metrics = ProviderMetrics(provider)
        token = _provider.set(metrics)
        try:
            yield observation, metrics
        finally:
            _provider.reset(token)
            try:
                metrics.summarize(observation, model)
            except Exception:
                LOGGER.warning("provider_metrics_failed")
