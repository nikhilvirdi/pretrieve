import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.cache.plan_cache import PlanCacheError
from app.config import Settings
from app.llm.generator import GenerationError
from app.llm.llm_router import ClassificationError
from app.models.query import MAX_QUESTION_LENGTH, QueryRequest, QueryResponse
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
    yield


app = FastAPI(title="Pretrieve", lifespan=lifespan, openapi_url=None)


@app.exception_handler(RequestValidationError)
async def invalid_request(
    _request: Request, _error: RequestValidationError
) -> JSONResponse:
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
def query(request: QueryRequest) -> QueryResponse:
    try:
        return run_query(request.question)
    except QueryTooLongError:
        raise HTTPException(
            422, "Question exceeds the embedding model's 256-token limit."
        ) from None
    except (PlanCacheError, RetrievalError):
        raise HTTPException(
            503, "The query service is temporarily unavailable."
        ) from None
    except (ClassificationError, PlanningError, GenerationError, ValidationError):
        raise HTTPException(
            502, "A query provider returned an unusable result."
        ) from None
    except Exception:
        raise HTTPException(500, "The query could not be completed.") from None
