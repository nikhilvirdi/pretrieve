from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
from httpx import ReadTimeout
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from app.models.plan import Plan, QueryType, SearchMode
from app.retriever import retriever


class TestEmbeddings(Embeddings):
    special_tokens = 2
    max_sequence_length = 256

    def token_count(self, query: str) -> int:
        return len(query.split())

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.1, *([0.0] * 382)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [
            [1.0, (index + 1) / 15, *([0.0] * 382)] for index, _ in enumerate(texts)
        ]


def make_plan(sources, mode=SearchMode.SIMILARITY, top_k=3) -> Plan:
    return Plan(
        query_type=QueryType.POLICY,
        doc_subset=sources,
        top_k=top_k,
        search_mode=mode,
        created_at=datetime.now(UTC),
    )


@pytest.fixture
def store(monkeypatch):
    client = QdrantClient(":memory:")
    client.create_collection(
        retriever.COLLECTION,
        models.VectorParams(size=384, distance=models.Distance.COSINE),
    )
    embeddings = TestEmbeddings()
    store = QdrantVectorStore(
        client,
        retriever.COLLECTION,
        embedding=embeddings,
        validate_collection_config=False,
    )
    documents = [
        Document(
            page_content=f"Excerpt {index} from {source}",
            metadata={
                "source": source,
                "file": f"{source}.md",
                "section_title": "Section",
                "chunk_id": str(index),
            },
        )
        for source, indices in (("asvs", range(0, 6)), ("cheatsheets", range(6, 12)))
        for index in indices
    ]
    store.add_documents(documents)
    monkeypatch.setattr(retriever, "_resources", lambda: (embeddings, store))
    yield store
    client.close()


@pytest.mark.parametrize(
    "sources", [["asvs"], ["cheatsheets"], ["asvs", "cheatsheets"]]
)
def test_similarity_uses_source_filter_top_k_and_preserves_payload(
    store, sources
) -> None:
    original = "  Preserve the original search query.  "
    store.similarity_search = Mock(wraps=store.similarity_search)
    docs = retriever.execute_plan(make_plan(sources, top_k=5), original)

    assert len(docs) == 5
    assert {doc.metadata["source"] for doc in docs}.issubset(sources)
    assert all(
        doc.metadata["section_title"] == "Section"
        and doc.page_content.startswith("Excerpt")
        for doc in docs
    )
    store.similarity_search.assert_called_once()
    assert store.similarity_search.call_args.args == (original,)
    condition = store.similarity_search.call_args.kwargs["filter"].must[0]
    assert condition.key == "metadata.source" and condition.match.any == sources


def test_mmr_uses_explicit_candidate_pool_and_diversity(store) -> None:
    store.max_marginal_relevance_search = Mock(
        wraps=store.max_marginal_relevance_search
    )
    docs = retriever.execute_plan(
        make_plan(["cheatsheets"], SearchMode.MMR, 4), "Test query"
    )
    assert len(docs) == 4 and {doc.metadata["source"] for doc in docs} == {
        "cheatsheets"
    }
    kwargs = store.max_marginal_relevance_search.call_args.kwargs
    assert (kwargs["k"], kwargs["fetch_k"], kwargs["lambda_mult"]) == (4, 20, 0.5)


def test_hybrid_rejects_before_resource_initialization(monkeypatch) -> None:
    resources = Mock()
    monkeypatch.setattr(retriever, "_resources", resources)
    with pytest.raises(retriever.RetrievalError, match="Hybrid"):
        retriever.execute_plan(make_plan(["asvs"], SearchMode.HYBRID), "Test query")
    resources.assert_not_called()


def test_empty_results_and_safe_qdrant_failure(store) -> None:
    plan = make_plan(["asvs"])
    store.similarity_search = Mock(return_value=[])
    assert retriever.execute_plan(plan, "Test query") == []
    store.similarity_search.side_effect = ReadTimeout("private error")
    with pytest.raises(
        retriever.RetrievalError, match="Document retrieval failed"
    ) as raised:
        retriever.execute_plan(plan, "Test query")
    assert "private error" not in str(raised.value)
    assert raised.value.__suppress_context__


def test_out_of_plan_source_is_rejected(store) -> None:
    store.similarity_search = Mock(
        return_value=[
            Document(page_content="Example", metadata={"source": "cheatsheets"})
        ]
    )
    with pytest.raises(retriever.RetrievalError, match="did not match"):
        retriever.execute_plan(make_plan(["asvs"]), "Test query")


def test_over_budget_query_is_rejected_before_search(store) -> None:
    store.similarity_search = Mock()
    with pytest.raises(retriever.QueryTooLongError):
        retriever.execute_plan(make_plan(["asvs"]), "word " * 255)
    store.similarity_search.assert_not_called()
