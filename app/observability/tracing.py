import logging
from base64 import b64encode
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter
from typing import Literal

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langfuse import Langfuse
from langfuse._client.resource_manager import LangfuseResourceManager
from opentelemetry.context import Context, attach, detach
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider

from app.observability.privacy import (
    MARKER,
    TELEMETRY_HOSTS,
    TelemetrySession,
    sanitize_span,
)
from app.serving_config import ServingSettings

LOGGER = logging.getLogger(__name__)
# Frozen text-token list-price assumptions for benchmark estimates, in USD per 1M.
PRICES = {
    "gemini-3.5-flash": (1.50, 0.15, 9.00),
    "openai/gpt-oss-120b": (0.15, 0.075, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.037, 0.30),
}
MAX_USAGE_BODY_BYTES = 256 * 1024
_client: ContextVar[Langfuse | None] = ContextVar("langfuse_client", default=None)


class _MetadataExporter(OTLPSpanExporter):
    def __init__(
        self,
        *,
        sanitizer: Callable[[ReadableSpan], ReadableSpan | None] = sanitize_span,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.sanitizer = sanitizer

    def export(self, spans: Sequence[ReadableSpan]):
        return super().export(
            [safe for span in spans if (safe := self.sanitizer(span)) is not None]
        )


def is_configured(settings: ServingSettings) -> bool:
    url = settings.langfuse_host
    return (
        settings.langfuse_tracing_enabled
        and url.scheme == "https"
        and url.host in TELEMETRY_HOSTS
        and url.port in (None, 443)
        and url.path in (None, "/")
        and not (url.username or url.password or url.query or url.fragment)
        and bool(
            settings.langfuse_public_key
            and settings.langfuse_public_key.get_secret_value().strip()
        )
        and bool(
            settings.langfuse_secret_key
            and settings.langfuse_secret_key.get_secret_value().strip()
        )
    )


def create_client(
    settings: ServingSettings,
    *,
    sanitizer: Callable[[ReadableSpan], ReadableSpan | None] = sanitize_span,
) -> Langfuse | None:
    if not is_configured(settings):
        if settings.langfuse_tracing_enabled:
            LOGGER.warning("tracing_settings_rejected")
        return None
    try:
        public_key = settings.langfuse_public_key.get_secret_value()
        secret_key = settings.langfuse_secret_key.get_secret_value()
        url = str(settings.langfuse_host).rstrip("/")
        auth = b64encode(f"{public_key}:{secret_key}".encode()).decode("ascii")
        endpoint = f"{url}/api/public/otel/v1/traces"
        with ExitStack() as pending:
            session = pending.enter_context(TelemetrySession(endpoint, f"Basic {auth}"))
            exporter = _MetadataExporter(
                endpoint=endpoint,
                sanitizer=sanitizer,
                headers={
                    "Authorization": f"Basic {auth}",
                    "x-langfuse-ingestion-version": "4",
                },
                timeout=5,
                session=session,
            )
            pending.callback(exporter.shutdown)
            provider = TracerProvider(resource=Resource({"service.name": "pretrieve"}))
            pending.callback(provider.shutdown)
            client = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                base_url=url,
                tracer_provider=provider,
                should_export_span=lambda span: (
                    (span.attributes or {}).get(MARKER) == '"pretrieve"'
                ),
                span_exporter=exporter,
                flush_at=32,
                flush_interval=2,
            )
            pending.pop_all()
            return client
    except Exception:
        LOGGER.warning("tracing_setup_failed")
        return None


def flush(client: Langfuse) -> None:
    try:
        client.flush()
    except Exception:
        LOGGER.warning("tracing_flush_failed")


def shutdown(client: Langfuse) -> None:
    manager = getattr(client, "_resources", None)
    try:
        client.shutdown()
    except Exception:
        LOGGER.warning("tracing_shutdown_failed")
    finally:
        if isinstance(manager, LangfuseResourceManager):
            # The pinned SDK caches resource managers by public key after shutdown.
            with manager._lock:
                for key, current in tuple(manager._instances.items()):
                    if current is manager:
                        del manager._instances[key]
            try:
                if manager.tracer_provider is not None:
                    manager.tracer_provider.shutdown()
            except Exception:
                LOGGER.warning("tracing_provider_shutdown_failed")
            try:
                manager.httpx_client.close()
            except Exception:
                LOGGER.warning("tracing_transport_shutdown_failed")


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
        except Exception:
            LOGGER.warning("observation_start_failed")
            manager = None
        else:
            try:
                observation.trace_id = span.trace_id
            except Exception:
                LOGGER.warning("observation_identifier_failed")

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


def current_observation() -> Observation | None:
    return _current.get()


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


def _combine_tokens(usage: dict, raw: dict, target: str, extra: str) -> None:
    count = raw.get(extra)
    if target in usage and type(count) is int and count >= 0:
        usage[target] += count


def _wire_usage(provider: str, data: dict) -> dict[str, int]:
    if provider == "gemini":
        raw = data.get("usageMetadata")
        result = _usage(
            raw,
            (
                "promptTokenCount",
                "candidatesTokenCount",
                "totalTokenCount",
                "cachedContentTokenCount",
            ),
        )
        if isinstance(raw, dict):
            _combine_tokens(result, raw, "input", "toolUsePromptTokenCount")
            _combine_tokens(result, raw, "output", "thoughtsTokenCount")
            for field, wire in (
                ("reasoning_output", "thoughtsTokenCount"),
                ("tool_input", "toolUsePromptTokenCount"),
            ):
                if type(raw.get(wire)) is int and raw[wire] >= 0:
                    result[field] = raw[wire]
        return result
    raw = data.get("usage")
    result = _usage(
        raw, ("prompt_tokens", "completion_tokens", "total_tokens", "unused")
    )
    details = raw.get("prompt_tokens_details") if isinstance(raw, dict) else None
    if isinstance(details, dict):
        cached = details.get("cached_tokens")
        if type(cached) is int and cached >= 0:
            result["cached_input"] = cached
    return result


def _estimate(usage: dict, model: str) -> dict[str, float]:
    price = PRICES.get(model)
    if price is None:
        return {}
    estimate = {}
    cached = usage.get("cached_input", 0)
    if "input" in usage and cached <= usage["input"]:
        estimate["input"] = (
            (usage["input"] - cached) * price[0] + cached * price[1]
        ) / 1_000_000
    if "output" in usage:
        estimate["output"] = usage["output"] * price[2] / 1_000_000
    if estimate:
        estimate["total"] = sum(estimate.values())
    return estimate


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

    def on_llm_error(self, error: BaseException, **kwargs) -> None:
        if isinstance(response := kwargs.get("response"), LLMResult):
            self.on_llm_end(response)

    def end_http_attempt(
        self,
        status: int | None = None,
        *,
        redirect: bool = False,
        body_usage: dict | None = None,
        body_error: bool = False,
    ) -> None:
        if self.started is None:
            return
        attempt = {"duration_ms": round((perf_counter() - self.started) * 1000, 2)}
        if status is not None:
            attempt["http_status"] = status
        attempt["status"] = (
            "transport_error"
            if status is None or body_error
            else "redirect"
            if redirect
            else "http_error"
            if not 200 <= status < 300
            else "http_success"
        )
        if body_usage is not None:
            attempt.update(usage=body_usage, usage_source="provider_response")
        self.attempts.append(attempt)
        self.started = None

    def summarize(self, observation: Observation, model: str) -> None:
        self.end_http_attempt()
        requests = [
            attempt for attempt in self.attempts if attempt["status"] != "redirect"
        ]
        if self.usage and (
            not requests
            or requests[-1]["status"] == "http_success"
            and "usage" not in requests[-1]
        ):
            if not requests:
                requests = [{"status": "http_unobserved"}]
            requests[-1].update(usage=self.usage, usage_source="sdk_callback")

        observed = bool(self.attempts)
        observation.metadata.update(
            http_attempts=self.attempts,
            http_attempt_count=len(self.attempts) if observed else None,
            retry_count=len(requests) - 1 if requests and observed else None,
            redirect_count=len(self.attempts) - len(requests) if observed else None,
        )
        if not requests:
            requests = [{"status": "http_unobserved"}]

        usage: dict[str, int] = {}
        cost: dict[str, float] = {}
        coverage = dict.fromkeys(
            ("input", "output", "total", "cached_input", "cost"), 0
        )
        for attempt in requests:
            known = attempt.get("usage", {})
            for key in ("input", "output", "total", "cached_input"):
                if key in known:
                    coverage[key] += 1
                    usage[key] = usage.get(key, 0) + known[key]
            estimate = _estimate(known, model)
            if estimate:
                attempt["estimated_cost"] = estimate
                if "input" in estimate:
                    attempt["cache_discount_assumed_zero"] = "cached_input" not in known
                coverage["cost"] += {"input", "output"} <= estimate.keys()
                for key, value in estimate.items():
                    cost[key] = cost.get(key, 0.0) + value

        if "cached_input" in usage:
            observation.metadata["cached_input_tokens"] = usage.pop("cached_input")
        observation.metadata.update(
            usage_available=bool(usage),
            usage_coverage={
                key: {"known": n, "expected": len(requests)}
                for key, n in coverage.items()
            },
        )
        if not observed and self.usage:
            observation.metadata["unobserved_http_usage"] = self.usage
        observation.usage = usage
        observation.cost = cost
        if cost:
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
        if response.has_redirect_location:
            metrics.end_http_attempt(response.status_code, redirect=True)
            return
        length = response.headers.get("content-length", "").lstrip("0")
        if (
            length.isascii()
            and length.isdigit()
            and (
                len(length) > len(str(MAX_USAGE_BODY_BYTES))
                or int(length) > MAX_USAGE_BODY_BYTES
            )
        ):
            metrics.end_http_attempt(response.status_code)
            return
        try:
            body = response.read()
        except Exception:
            metrics.end_http_attempt(response.status_code, body_error=True)
            raise
        try:
            data = response.json() if len(body) <= MAX_USAGE_BODY_BYTES else None
        except (ValueError, RecursionError):
            data = None
        metrics.end_http_attempt(
            response.status_code,
            body_usage=_wire_usage(metrics.provider, data)
            if isinstance(data, dict)
            else None,
        )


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
