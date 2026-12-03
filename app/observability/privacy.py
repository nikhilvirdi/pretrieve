import json
import math
import re

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import SpanContext, Status
from requests import Session
from requests.exceptions import ContentDecodingError
from requests.structures import CaseInsensitiveDict

from app.http_encoding import ACCEPT_ENCODING, uses_zstandard
from app.serving_config import GEMINI_MODEL, GROQ_MODELS

PREFIX = "langfuse.observation."
METADATA = f"{PREFIX}metadata."
MARKER = f"{METADATA}instrumentation"
SPAN_NAMES = frozenset(
    {
        "query",
        "retrieval",
        "generation",
        "gemini",
        "groq",
    }
)
TELEMETRY_HOSTS = frozenset({"cloud.langfuse.com", "us.cloud.langfuse.com"})
REQUEST_ID = re.compile(r"[0-9a-f]{32}\Z")
USAGE = dict.fromkeys(
    ("input", "output", "total", "cached_input", "reasoning_output", "tool_input"), int
)
COST = dict.fromkeys(("input", "output", "total"), float)
FAILURES = frozenset(
    {
        "invalid_request",
        "invalid_output",
        "invalid_citation",
        "authentication_failed",
        "upstream_authentication_failed",
        "unavailable",
        "upstream_failure",
        "upstream_timeout",
        "invalid_upstream_response",
        "query_timeout",
        "internal_error",
        "destination_rejected",
        "timeout",
        "rate_limit",
        "provider_error",
        "QueryDeadlineExceeded",
        "ProviderError",
        "TransientProviderError",
        "ValidationError",
        "RuntimeError",
        "HTTPException",
        "Exception",
    }
)
ATTEMPT = {
    "status": frozenset(
        {"transport_error", "redirect", "http_error", "http_success", "http_unobserved"}
    ),
    "http_status": int,
    "duration_ms": float,
    "usage": USAGE,
    "usage_source": frozenset({"provider_response", "sdk_callback"}),
    "estimated_cost": COST,
    "cache_discount_assumed_zero": bool,
}
ATTRIBUTES = {
    f"{PREFIX}type": frozenset({"span", "generation", "retriever"}),
    f"{PREFIX}level": frozenset({"ERROR", "WARNING", "DEFAULT"}),
    f"{PREFIX}status_message": FAILURES,
    f"{PREFIX}model.name": GROQ_MODELS | {GEMINI_MODEL},
}
JSON_ATTRIBUTES = {
    f"{PREFIX}usage_details": USAGE,
    f"{PREFIX}cost_details": COST,
    **{
        f"{METADATA}{key}": kind
        for key, kind in {
            "instrumentation": frozenset({"pretrieve"}),
            "request_id": REQUEST_ID,
            "status": frozenset({"failure", "success"}),
            "outcome": frozenset({"answered", "insufficient_evidence"}),
            "failed_stage": SPAN_NAMES | {"validation"},
            "failure_category": FAILURES,
            "provider": frozenset({"gemini", "groq"}),
            "operation": frozenset({"generation"}),
            "cost_kind": frozenset({"estimated_list_price_usd"}),
            "http_attempts": (ATTEMPT,),
            "usage_coverage": dict.fromkeys(
                ("input", "output", "total", "cached_input", "cost"),
                {"known": int, "expected": int},
            ),
            "unobserved_http_usage": USAGE,
            **dict.fromkeys(
                (
                    "fallback",
                    "fallback_used",
                    "usage_available",
                    "validated",
                ),
                bool,
            ),
            **dict.fromkeys(
                (
                    "http_status",
                    "http_error_status",
                    "retrieved_chunks",
                    "http_attempt_count",
                    "retry_count",
                    "redirect_count",
                    "cached_input_tokens",
                    "returned_context_tokens",
                ),
                int,
            ),
            **dict.fromkeys(
                (
                    "latency_ms",
                    "candidate_ranking_ms",
                    "parent_selection_ms",
                ),
                float,
            ),
        }.items()
    },
}


def _allow(value, rule):
    if isinstance(rule, frozenset):
        return value if isinstance(value, str) and value in rule else None
    if rule is REQUEST_ID:
        return value if isinstance(value, str) and REQUEST_ID.fullmatch(value) else None
    if rule is int:
        return value if type(value) is int and 0 <= value <= 2**53 - 1 else None
    if rule is float:
        return (
            value
            if type(value) in (int, float)
            and 0 <= value <= 2**53 - 1
            and math.isfinite(value)
            else None
        )
    if rule is bool:
        return value if type(value) is bool else None
    if isinstance(rule, tuple) and isinstance(value, list):
        return [
            clean for item in value[:12] if (clean := _allow(item, rule[0])) is not None
        ]
    if isinstance(rule, dict) and isinstance(value, dict):
        return {
            key: clean
            for key, child in rule.items()
            if (clean := _allow(value.get(key), child)) is not None
        }
    return None


def _safe_attributes(attributes: dict, plain: dict, encoded: dict) -> dict:
    safe = {}
    for key, value in attributes.items():
        if key in plain and (clean := _allow(value, plain[key])) is not None:
            safe[key] = clean
        elif key in encoded and isinstance(value, str) and len(value) <= 16_384:
            try:
                decoded = json.loads(value)
            except (ValueError, RecursionError):
                continue
            if (clean := _allow(decoded, encoded[key])) is not None:
                safe[key] = json.dumps(clean, allow_nan=False)
    return safe


def _context(context: SpanContext | None) -> SpanContext | None:
    if context is None:
        return None
    return SpanContext(
        context.trace_id, context.span_id, context.is_remote, context.trace_flags
    )


def sanitize_span(
    span: ReadableSpan,
    *,
    names: frozenset[str] = SPAN_NAMES,
    plain: dict = ATTRIBUTES,
    encoded: dict = JSON_ATTRIBUTES,
) -> ReadableSpan | None:
    attributes = span.attributes or {}
    if span.name not in names or attributes.get(MARKER) != '"pretrieve"':
        return None
    return ReadableSpan(
        name=span.name,
        context=_context(span.context),
        parent=_context(span.parent),
        resource=Resource({"service.name": "pretrieve"}),
        attributes=_safe_attributes(attributes, plain, encoded),
        status=Status(span.status.status_code),
        kind=span.kind,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=InstrumentationScope("pretrieve"),
    )


class TelemetrySession(Session):
    """Send the allowed export body to one endpoint without ambient HTTP settings."""

    def __init__(self, endpoint: str, authorization: str):
        super().__init__()
        self.trust_env = False
        self.endpoint = endpoint
        self.authorization = authorization

    @staticmethod
    def _reject_zstandard_response(response, **_kwargs) -> None:
        if uses_zstandard(response.headers.get("Content-Encoding", "")):
            response.close()
            raise ContentDecodingError(
                "The telemetry response uses an unsupported encoding."
            )

    def send(self, request, **kwargs):
        if (
            request.url != self.endpoint
            or request.method != "POST"
            or not isinstance(request.body, bytes)
            or len(request.body) > 1024 * 1024
        ):
            raise ValueError("The telemetry destination is not approved.")
        compression = request.headers.get("Content-Encoding")
        request.headers = CaseInsensitiveDict(
            {
                "Authorization": self.authorization,
                "Accept-Encoding": ACCEPT_ENCODING,
                "Content-Type": "application/x-protobuf",
                "Content-Length": str(len(request.body)),
                "x-langfuse-ingestion-version": "4",
                **(
                    {"Content-Encoding": compression}
                    if compression in {"gzip", "deflate"}
                    else {}
                ),
            }
        )
        request.hooks["response"] = [
            self._reject_zstandard_response,
            *request.hooks["response"],
        ]
        return super().send(
            request,
            **(
                kwargs
                | {
                    "allow_redirects": False,
                    "proxies": {},
                    "verify": True,
                    "cert": None,
                }
            ),
        )
