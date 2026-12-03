from functools import cache
from ipaddress import ip_address
from threading import Lock

from httpx import Limits
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from app.config import Settings
from app.ingestion.ingest import (
    COLLECTION,
    SOURCE_FIELD,
    VECTOR_DIMENSION,
    CorpusEmbeddings,
    load_embeddings,
)
from app.models.plan import Plan, SearchMode
from app.request_limits import QueryDeadlineExceeded, check_deadline, query_budget

MMR_FETCH_K = 20
MMR_DIVERSITY = 0.5
_RESOURCE_LOCK = Lock()


class RetrievalError(RuntimeError):
    pass


class QueryTooLongError(ValueError):
    pass


@cache
def _embeddings() -> CorpusEmbeddings:
    return load_embeddings(32, local_only=query_budget.get() is not None)


@cache
def _resources() -> QdrantVectorStore:
    url = Settings().qdrant_url
    host = (url.host or "").strip("[]")
    try:
        loopback = ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    limits = (
        Limits(max_connections=10, max_keepalive_connections=10) if loopback else None
    )
    client = QdrantClient(url=str(url), timeout=5, limits=limits)
    try:
        vectors = client.get_collection(COLLECTION).config.params.vectors
        if isinstance(vectors, dict):
            vectors = vectors.get("")
        if (
            vectors is None
            or vectors.size != VECTOR_DIMENSION
            or vectors.distance != models.Distance.COSINE
        ):
            raise RetrievalError(
                "Qdrant collection must use unnamed 384-dimensional cosine vectors."
            )
        return QdrantVectorStore(
            client,
            COLLECTION,
            embedding=_embeddings(),
            validate_collection_config=False,
        )
    except Exception:
        client.close()
        raise


def validate_query_tokens(query: str) -> CorpusEmbeddings:
    budget = query_budget.get()
    acquired = (
        _RESOURCE_LOCK.acquire(timeout=budget.remaining())
        if budget
        else _RESOURCE_LOCK.acquire()
    )
    if not acquired:
        raise QueryDeadlineExceeded(
            "The query deadline expired during model initialization."
        )
    try:
        check_deadline()
        embeddings = _embeddings()
    except QueryDeadlineExceeded:
        raise
    except Exception:
        raise RetrievalError("The retrieval model is unavailable.") from None
    finally:
        _RESOURCE_LOCK.release()
    check_deadline()
    if (
        embeddings.token_count(query) + embeddings.special_tokens
        > embeddings.max_sequence_length
    ):
        raise QueryTooLongError(
            "Question exceeds the embedding model's 256-token limit."
        )
    return embeddings


def execute_plan(plan: Plan, query: str) -> list[Document]:
    plan = Plan.model_validate(plan)
    if plan.search_mode is SearchMode.HYBRID:
        raise RetrievalError("Hybrid retrieval is unavailable.")

    source_filter = models.Filter(
        must=[
            models.FieldCondition(
                key=SOURCE_FIELD, match=models.MatchAny(any=plan.doc_subset)
            )
        ]
    )
    try:
        embeddings = validate_query_tokens(query)
        with _RESOURCE_LOCK:
            check_deadline()
            store = _resources()
        check_deadline()
        if plan.search_mode is SearchMode.MMR:
            points = store.client.query_points(
                collection_name=COLLECTION,
                query=models.NearestQuery(
                    nearest=embeddings.embed_query(query),
                    mmr=models.Mmr(
                        candidates_limit=MMR_FETCH_K, diversity=MMR_DIVERSITY
                    ),
                ),
                using=store.vector_name,
                query_filter=source_filter,
                limit=plan.top_k,
                with_payload=True,
                with_vectors=False,
            ).points
            documents = [
                store._document_from_point(
                    point,
                    COLLECTION,
                    store.content_payload_key,
                    store.metadata_payload_key,
                )
                for point in points
            ]
        else:
            documents = store.similarity_search(
                query, k=plan.top_k, filter=source_filter
            )
    except (QueryTooLongError, QueryDeadlineExceeded):
        raise
    except Exception:
        raise RetrievalError("Document retrieval failed.") from None

    if len(documents) > plan.top_k or any(
        document.metadata.get("source") not in plan.doc_subset for document in documents
    ):
        raise RetrievalError("Retrieved documents did not match the plan.")
    return documents
