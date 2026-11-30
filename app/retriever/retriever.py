from functools import cache
from threading import Lock

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from app.config import Settings
from app.ingestion.ingest import (
    COLLECTION,
    SOURCE_FIELD,
    CorpusEmbeddings,
    load_embeddings,
)
from app.models.plan import Plan, SearchMode

MMR_FETCH_K = 20
MMR_DIVERSITY = 0.5
_RESOURCE_LOCK = Lock()


class RetrievalError(RuntimeError):
    pass


class QueryTooLongError(ValueError):
    pass


@cache
def _resources() -> tuple[CorpusEmbeddings, QdrantVectorStore]:
    embeddings = load_embeddings(32)
    client = QdrantClient(url=str(Settings().qdrant_url), timeout=5)
    store = QdrantVectorStore(
        client, COLLECTION, embedding=embeddings, validate_collection_config=False
    )
    return embeddings, store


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
        with _RESOURCE_LOCK:
            embeddings, store = _resources()
        if (
            embeddings.token_count(query) + embeddings.special_tokens
            > embeddings.max_sequence_length
        ):
            raise QueryTooLongError(
                "Question exceeds the embedding model's 256-token limit."
            )
        if plan.search_mode is SearchMode.MMR:
            documents = store.max_marginal_relevance_search(
                query,
                k=plan.top_k,
                fetch_k=MMR_FETCH_K,
                lambda_mult=MMR_DIVERSITY,
                filter=source_filter,
            )
        else:
            documents = store.similarity_search(
                query, k=plan.top_k, filter=source_filter
            )
    except QueryTooLongError:
        raise
    except Exception:
        raise RetrievalError("Document retrieval failed.") from None

    if len(documents) > plan.top_k or any(
        document.metadata.get("source") not in plan.doc_subset for document in documents
    ):
        raise RetrievalError("Retrieved documents did not match the plan.")
    return documents
