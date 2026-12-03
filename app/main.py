import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError, ResponseValidationError
from fastapi.responses import JSONResponse
from langfuse import Langfuse
from pydantic import ValidationError
from pydantic_settings import SettingsError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import State
from starlette.exceptions import HTTPException
from starlette.responses import Response

from app.lexical.artifact import IndexUnavailable
from app.lexical.retrieval import LexicalRetriever
from app.llm.answer import AnswerGenerator
from app.llm.provider import ProviderError
from app.models.answer import MAX_QUESTION_LENGTH, QueryRequest
from app.models.static import QueryError, StaticQueryResponse
from app.observability.tracing import create_client, query_trace, shutdown
from app.request_limits import (
    QUERY_PATHS,
    QueryBodyLimit,
    QueryDeadlineExceeded,
    check_deadline,
    query_budget,
)
from app.serving_config import ServingSettings
from app.static_pipeline import StaticPipeline

LOGGER = logging.getLogger(__name__)
LOG_FIELDS = {
    "provider",
    "reason",
    "trace_id",
    "request_id",
    "http_status",
    "failure_category",
    "outcome",
    "duration_ms",
    "retrieval_ms",
    "generation_ms",
    "candidate_ranking_ms",
    "parent_selection_ms",
    "retrieved_chunks",
    "returned_context_tokens",
    "generation_attempts",
    "provider_failures",
    "total_tokens",
    "usage_complete",
    "validated",
    "error_type",
    "in_flight",
    "concurrency_limit",
    "dispatch_wait_ms",
    "provider_fallbacks",
    "transport_attempts",
    "transport_retries",
    "transport_counts_complete",
}


class _AppLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "event": record.getMessage(),
                **{
                    key: record.__dict__[key]
                    for key in LOG_FIELDS
                    if key in record.__dict__
                },
            }
        )


def _settings() -> tuple[ServingSettings, bool]:
    try:
        return ServingSettings(), True
    except ValidationError as error:
        fields = {
            issue["loc"][0]
            for issue in error.errors(include_input=False)
            if issue["loc"]
        }
        if fields and fields <= {"langfuse_host", "langfuse_tracing_enabled"}:
            LOGGER.warning("tracing_settings_rejected")
            try:
                return ServingSettings(
                    langfuse_host=ServingSettings.model_fields["langfuse_host"].default,
                    langfuse_tracing_enabled=False,
                ), True
            except (ValidationError, SettingsError, OSError, UnicodeError):
                pass
    except (SettingsError, OSError, UnicodeError):
        pass
    LOGGER.warning("readiness_rejected", extra={"reason": "invalid_settings"})
    return ServingSettings.model_construct(), False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger = logging.getLogger("app")
    if not logger.hasHandlers():
        handler = logging.StreamHandler()
        handler.setFormatter(_AppLogFormatter())
        logger.addHandler(handler)
    settings, valid = _settings()
    logger.setLevel(settings.log_level)
    state = app.state
    state.settings = settings
    state.inference = settings.inference_profile() if valid else None
    state.query_workers = set()
    state.pipeline = None
    state.tracing = None
    async with AsyncExitStack() as resources:
        try:
            if valid:
                state.tracing = create_client(settings)
                if state.inference is None:
                    LOGGER.warning(
                        "readiness_rejected", extra={"reason": "no_inference_profile"}
                    )
                else:
                    await _initialize_pipeline(state, resources)
            yield
        finally:
            state.pipeline = None
            try:
                if state.query_workers:
                    drain = asyncio.gather(*state.query_workers, return_exceptions=True)
                    try:
                        await asyncio.shield(drain)
                    except asyncio.CancelledError:
                        await drain
                        raise
            finally:
                if state.tracing is not None:
                    await run_in_threadpool(shutdown, state.tracing)
                state.tracing = None
                state.inference = None


async def _initialize_pipeline(state: State, resources: AsyncExitStack) -> None:
    try:
        retriever = await run_in_threadpool(
            LexicalRetriever.open, state.settings.lexical_index_path
        )
        async with AsyncExitStack() as provider_resources:
            generator = AnswerGenerator(state.inference, provider_resources)
            resources.push_async_callback(provider_resources.pop_all().aclose)
        state.pipeline = StaticPipeline(retriever, generator)
    except IndexUnavailable as error:
        LOGGER.warning("readiness_rejected", extra={"reason": error.reason})
    except Exception as error:
        LOGGER.error(
            "readiness_rejected",
            extra={
                "reason": "initialization_failure",
                "error_type": type(error).__name__,
            },
        )


app = FastAPI(
    title="Pretrieve", version="2.0.0", lifespan=lifespan, docs_url=None, redoc_url=None
)
app.add_middleware(QueryBodyLimit)


class QueryFailure(Exception):
    def __init__(self, status: int, code: str, detail: str, *, retry: bool = False):
        self.status = status
        self.code = code
        self.detail = detail
        self.retry = retry


def unavailable() -> QueryFailure:
    return QueryFailure(
        503, "unavailable", "The query service is temporarily unavailable."
    )


def timed_out() -> QueryFailure:
    return QueryFailure(504, "query_timeout", "The query deadline expired.")


@app.exception_handler(QueryFailure)
async def query_failure(request: Request, error: QueryFailure) -> JSONResponse:
    request.state.query_outcome = error.code
    return JSONResponse(
        status_code=error.status,
        content=QueryError(detail=error.detail, code=error.code).model_dump(),
        headers={"Retry-After": "1"} if error.retry else None,
    )


@app.exception_handler(HTTPException)
async def framework_error(request: Request, error: HTTPException) -> Response:
    if (
        request.method == "POST"
        and request.url.path in QUERY_PATHS
        and error.status_code == 400
    ):
        return await query_failure(
            request,
            QueryFailure(
                400, "invalid_request", "The request body could not be parsed."
            ),
        )
    return await http_exception_handler(request, error)


@app.exception_handler(ResponseValidationError)
async def invalid_response(
    request: Request, _error: ResponseValidationError
) -> JSONResponse:
    budget = query_budget.get()
    LOGGER.error(
        "invalid_api_response",
        extra={"request_id": budget.request_id if budget else None},
    )
    return await query_failure(
        request,
        QueryFailure(500, "internal_error", "The query could not be completed."),
    )


@app.exception_handler(RequestValidationError)
async def invalid_request(
    request: Request, _error: RequestValidationError
) -> JSONResponse:
    if request.method == "POST" and request.url.path in QUERY_PATHS:
        with query_trace(request.app.state.tracing) as trace:
            trace.failure = "invalid_request"
            trace.metadata.update(
                http_status=422, failed_stage="validation", validated=False
            )
            if budget := query_budget.get():
                trace.metadata["request_id"] = budget.request_id
    request.state.query_outcome = "invalid_request"
    return JSONResponse(
        status_code=422,
        content=QueryError(
            code="invalid_request",
            detail=f"Provide a nonblank question of at most {MAX_QUESTION_LENGTH} characters.",
        ).model_dump(),
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready", responses={503: {"model": QueryError}})
async def ready(request: Request) -> dict[str, str]:
    if request.app.state.pipeline is None:
        raise unavailable()
    return {"status": "ready"}


QUERY_ERRORS = {
    400: {"model": QueryError, "description": "Invalid request framing"},
    408: {"model": QueryError, "description": "Request body timed out"},
    413: {"model": QueryError, "description": "Request body exceeds limit"},
    422: {"model": QueryError, "description": "Invalid question"},
    500: {"model": QueryError, "description": "Application failure"},
    502: {"model": QueryError, "description": "Upstream failure or invalid answer"},
    503: {
        "model": QueryError,
        "description": "Unavailable, busy, or provider rate limited",
    },
    504: {"model": QueryError, "description": "Request deadline or upstream timeout"},
}


@app.post("/query", responses=QUERY_ERRORS, deprecated=True)
@app.post("/v2/query", responses=QUERY_ERRORS)
async def query(request: QueryRequest, http_request: Request) -> StaticQueryResponse:
    http_request.state.query_validated = True
    state = http_request.app.state
    pipeline = state.pipeline
    budget = query_budget.get()
    if pipeline is None or budget is None:
        raise unavailable()
    try:
        budget.remaining()
    except QueryDeadlineExceeded:
        raise timed_out() from None
    workers: set[asyncio.Task[StaticQueryResponse]] = state.query_workers
    if len(workers) >= state.settings.query_concurrency:
        LOGGER.info(
            "query_saturated",
            extra={
                "request_id": budget.request_id,
                "in_flight": len(workers),
                "concurrency_limit": state.settings.query_concurrency,
            },
        )
        raise QueryFailure(503, "busy", "The query service is busy.", retry=True)

    task = asyncio.create_task(
        run_in_threadpool(
            _execute_query, request.question, pipeline, state.tracing, perf_counter()
        )
    )
    workers.add(task)

    def worker_finished(completed: asyncio.Task[StaticQueryResponse]) -> None:
        workers.discard(completed)
        if not completed.cancelled():
            completed.exception()

    task.add_done_callback(worker_finished)
    disconnect = asyncio.create_task(_disconnect(http_request))
    try:
        async with asyncio.timeout(budget.remaining()):
            done, _ = await asyncio.wait(
                {task, disconnect}, return_when=asyncio.FIRST_COMPLETED
            )
        if disconnect in done:
            disconnect.result()
            budget.stopped.set()
            raise QueryFailure(499, "client_disconnected", "The client disconnected.")
        result = task.result()
    except TimeoutError:
        budget.stopped.set()
        raise timed_out() from None
    except asyncio.CancelledError:
        budget.stopped.set()
        raise
    finally:
        disconnect.cancel()
        with suppress(asyncio.CancelledError):
            await disconnect
    http_request.state.query_outcome = result.outcome
    return result


async def _disconnect(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass


def _failure(error: Exception) -> QueryFailure:
    if isinstance(error, QueryDeadlineExceeded):
        return timed_out()
    if isinstance(error, ProviderError):
        match error.reason:
            case "invalid_output" | "invalid_citation":
                return QueryFailure(
                    502,
                    "invalid_upstream_response",
                    "A query provider returned an unusable result.",
                )
            case "authentication_failed":
                return QueryFailure(
                    502,
                    "upstream_authentication_failed",
                    "The configured query provider rejected authentication.",
                )
            case "rate_limit":
                return QueryFailure(
                    503, "rate_limit", "The query provider is temporarily rate limited."
                )
            case "timeout":
                return QueryFailure(
                    504, "upstream_timeout", "The query provider timed out."
                )
            case _:
                return QueryFailure(
                    502,
                    "upstream_failure",
                    "The query provider could not complete the request.",
                )
    return QueryFailure(500, "internal_error", "The query could not be completed.")


def _execute_query(
    question: str,
    pipeline: StaticPipeline,
    tracing: Langfuse | None,
    submitted_at: float,
) -> StaticQueryResponse:
    budget = query_budget.get()
    if budget is None:
        raise unavailable()
    with query_trace(tracing) as trace:
        trace.metadata["request_id"] = budget.request_id
        dispatch_wait_ms = round((perf_counter() - submitted_at) * 1000, 2)
        LOGGER.info(
            "query_worker_started",
            extra={
                "request_id": budget.request_id,
                "dispatch_wait_ms": dispatch_wait_ms,
            },
        )
        try:
            check_deadline()
            trace.metadata["validated"] = True
            result = pipeline.answer(question, budget.started_at, budget.request_id)
            check_deadline()
        except Exception as error:
            failure = _failure(error)
            trace.failure = failure.code
            trace.metadata["http_status"] = failure.status
            LOGGER.warning(
                "query_failed",
                extra={
                    "request_id": budget.request_id,
                    "failure_category": failure.code,
                    "error_type": type(error).__name__,
                },
            )
            raise failure from None
        trace.metadata.update(http_status=200, outcome=result.outcome)
        return result
