import asyncio
import logging
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Event
from time import monotonic, perf_counter
from uuid import uuid4

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.serving_config import InferenceProfile, ServingSettings

QUERY_PATHS = frozenset({"/query", "/v2/query"})
LOGGER = logging.getLogger(__name__)


class QueryDeadlineExceeded(TimeoutError):
    pass


@dataclass(frozen=True)
class QueryBudget:
    deadline: float
    inference: InferenceProfile | None
    request_id: str = field(default_factory=lambda: uuid4().hex)
    stopped: Event = field(default_factory=Event)
    started_at: float = field(default_factory=perf_counter)

    def remaining(self) -> float:
        seconds = self.deadline - monotonic()
        if self.stopped.is_set() or seconds <= 0:
            raise QueryDeadlineExceeded("The query deadline expired.")
        return seconds


query_budget: ContextVar[QueryBudget | None] = ContextVar("query_budget", default=None)


def bounded_timeout(seconds: float) -> float:
    budget = query_budget.get()
    return min(seconds, budget.remaining()) if budget else seconds


def check_deadline() -> None:
    if budget := query_budget.get():
        budget.remaining()


def inference_profile() -> InferenceProfile | None:
    budget = query_budget.get()
    return budget.inference if budget else None


class QueryBodyLimit:
    """Bound the JSON body before FastAPI parses it, including streamed requests."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] not in QUERY_PATHS
        ):
            await self.app(scope, receive, send)
            return

        settings = scope["app"].state.settings
        started_at = perf_counter()
        budget = QueryBudget(
            monotonic() + settings.query_deadline_seconds,
            scope["app"].state.inference,
            started_at=started_at,
        )
        status = None

        async def send_response(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message = {
                    **message,
                    "headers": [
                        *message.get("headers", []),
                        (
                            b"x-request-id",
                            budget.request_id.encode("ascii"),
                        ),
                    ],
                }
            await send(message)

        token = query_budget.set(budget)
        try:
            await self._read_body(scope, receive, send_response, budget, settings)
        finally:
            query_budget.reset(token)
            LOGGER.info(
                "query_complete",
                extra={
                    "request_id": budget.request_id,
                    "http_status": status,
                    "outcome": scope.get("state", {}).get("query_outcome"),
                    "validated": scope.get("state", {}).get("query_validated", False),
                    "duration_ms": round((perf_counter() - started_at) * 1000, 2),
                },
            )

    async def _read_body(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        budget: QueryBudget,
        settings: ServingSettings,
    ) -> None:
        limit = settings.query_body_bytes
        size_headers = [
            value for key, value in scope["headers"] if key == b"content-length"
        ]
        if size_headers and (len(size_headers) != 1 or not size_headers[0].isdigit()):
            await _reject(
                scope,
                receive,
                send,
                400,
                "invalid_request",
                "Invalid request body length.",
            )
            return
        if size_headers:
            length = size_headers[0].lstrip(b"0") or b"0"
            if len(length) > len(str(limit)) or int(length) > limit:
                await _reject(
                    scope,
                    receive,
                    send,
                    413,
                    "body_too_large",
                    "Request body too large.",
                )
                return

        body = bytearray()
        try:
            remaining = budget.remaining()
        except QueryDeadlineExceeded:
            await _reject(
                scope,
                receive,
                send,
                504,
                "query_timeout",
                "The query deadline expired.",
            )
            return
        body_deadline_first = settings.query_body_timeout_seconds < remaining
        try:
            async with asyncio.timeout(
                min(settings.query_body_timeout_seconds, remaining)
            ):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        scope.setdefault("state", {})["query_outcome"] = (
                            "client_disconnected"
                        )
                        return
                    chunk = message.get("body", b"")
                    if len(body) + len(chunk) > limit:
                        await _reject(
                            scope,
                            receive,
                            send,
                            413,
                            "body_too_large",
                            "Request body too large.",
                        )
                        return
                    body.extend(chunk)
                    if not message.get("more_body", False):
                        break
        except TimeoutError:
            if body_deadline_first:
                await _reject(
                    scope,
                    receive,
                    send,
                    408,
                    "body_timeout",
                    "The request body timed out.",
                )
            else:
                await _reject(
                    scope,
                    receive,
                    send,
                    504,
                    "query_timeout",
                    "The query deadline expired.",
                )
            return

        if size_headers and int(length) != len(body):
            await _reject(
                scope,
                receive,
                send,
                400,
                "invalid_request",
                "Invalid request body length.",
            )
            return

        pending = True

        async def buffered_receive() -> Message:
            nonlocal pending
            if pending:
                pending = False
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, buffered_receive, send)


async def _reject(
    scope: Scope, receive: Receive, send: Send, status: int, code: str, detail: str
) -> None:
    scope.setdefault("state", {})["query_outcome"] = code
    await JSONResponse({"detail": detail, "code": code}, status)(scope, receive, send)
