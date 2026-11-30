import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from app.cache.plan_cache import PlanCacheError
from app.config import Settings
from app.llm.generator import GenerationError
from app.llm.llm_router import ClassificationError
from app.models.query import MAX_QUESTION_LENGTH, QueryRequest, QueryResponse
from app.observability.tracing import create_client, flush, query_trace
from app.pipeline import run_query
from app.planning.planner import PlanningError
from app.retriever.retriever import QueryTooLongError, RetrievalError

LOG_FIELDS = {
    "provider",
    "query_type",
    "cache_hit",
    "retrieved_chunks",
    "duration_ms",
    "classification_ms",
    "plan_cache_ms",
    "retrieval_ms",
    "generation_ms",
    "doc_subset",
    "search_mode",
    "top_k",
    "insufficient_context",
    "operation",
    "reason",
    "stage",
    "failure_category",
    "trace_id",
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


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.settings = Settings()
    logger = logging.getLogger("app")
    if not logger.hasHandlers():
        handler = logging.StreamHandler()
        handler.setFormatter(_AppLogFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    app.state.tracing = create_client(app.state.settings)
    try:
        yield
    finally:
        if app.state.tracing is not None:
            await run_in_threadpool(flush, app.state.tracing)


app = FastAPI(title="Pretrieve", lifespan=lifespan, openapi_url=None)


@app.exception_handler(RequestValidationError)
async def invalid_request(
    request: Request, _error: RequestValidationError
) -> JSONResponse:
    if request.method == "POST" and request.url.path == "/query":
        with query_trace(request.app.state.tracing) as trace:
            trace.failure = "invalid_request"
            trace.metadata["http_status"] = 422
    return JSONResponse(
        status_code=422,
        content={
            "detail": f"Provide a nonblank question of at most {MAX_QUESTION_LENGTH} characters."
        },
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/query")
def query(request: QueryRequest, http_request: Request) -> QueryResponse:
    with query_trace(http_request.app.state.tracing) as trace:
        try:
            result = run_query(request.question)
        except Exception as error:
            if isinstance(error, QueryTooLongError):
                status, detail = (
                    422,
                    "Question exceeds the embedding model's 256-token limit.",
                )
            elif isinstance(error, (PlanCacheError, RetrievalError)):
                status, detail = 503, "The query service is temporarily unavailable."
            elif isinstance(
                error,
                (ClassificationError, PlanningError, GenerationError, ValidationError),
            ):
                status, detail = 502, "A query provider returned an unusable result."
            else:
                status, detail = 500, "The query could not be completed."
            trace.failure = type(error).__name__
            trace.metadata["http_status"] = status
            raise HTTPException(status, detail) from None
        trace.metadata["http_status"] = 200
        return result
