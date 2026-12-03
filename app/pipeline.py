import logging
from time import perf_counter

from app.cache.plan_cache import get_or_create_plan
from app.classifier.classifier import classify
from app.llm.generator import generate_answer
from app.models.query import QueryRequest, QueryResponse
from app.observability.tracing import observe, record_query
from app.request_limits import check_deadline, query_budget
from app.retriever.retriever import RetrievalError, execute_plan, validate_query_tokens

LOGGER = logging.getLogger(__name__)


def run_query(question: str) -> QueryResponse:
    query = QueryRequest(question=question).question
    started = perf_counter()
    stage = "validation"
    try:
        if budget := query_budget.get():
            if budget.inference is None:
                raise RetrievalError("Inference is not configured.")
            validate_query_tokens(query)
        check_deadline()
        stage = "classification"
        with observe("classification"):
            query_type = classify(query)
        record_query(query_type=query_type.value)
        classified_at = perf_counter()
        check_deadline()
        stage = "plan_cache"
        with observe("plan_cache") as cache:
            plan, hit = get_or_create_plan(query_type, query)
            cache.metadata["cache_hit"] = hit
        record_query(
            cache_hit=hit,
            doc_subset=plan.doc_subset,
            top_k=plan.top_k,
            search_mode=plan.search_mode.value,
        )
        planned_at = perf_counter()
        check_deadline()
        stage = "retrieval"
        with observe("retrieval", as_type="retriever") as retrieval:
            documents = execute_plan(plan, query)
            retrieval.metadata["retrieved_chunks"] = len(documents)
        record_query(retrieved_chunks=len(documents))
        retrieved_at = perf_counter()
        check_deadline()
        stage = "generation"
        with observe("generation"):
            answer, sources = generate_answer(query, documents)
    except Exception as error:
        record_query(failed_stage=stage, failure_category=type(error).__name__)
        LOGGER.warning(
            "query_failed",
            extra={
                "stage": stage,
                "failure_category": type(error).__name__,
                "duration_ms": round((perf_counter() - started) * 1000, 2),
            },
        )
        raise

    finished = perf_counter()
    latency = round((finished - started) * 1000, 2)
    LOGGER.info(
        "query_complete",
        extra={
            "query_type": query_type.value,
            "cache_hit": hit,
            "retrieved_chunks": len(documents),
            "classification_ms": round((classified_at - started) * 1000, 2),
            "plan_cache_ms": round((planned_at - classified_at) * 1000, 2),
            "retrieval_ms": round((retrieved_at - planned_at) * 1000, 2),
            "generation_ms": round((finished - retrieved_at) * 1000, 2),
            "duration_ms": latency,
        },
    )
    return QueryResponse(
        answer=answer,
        query_type=query_type,
        cache_hit=hit,
        plan=plan,
        sources=sources,
        latency_ms=latency,
    )
