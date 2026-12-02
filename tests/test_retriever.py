from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from httpx import ReadTimeout
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from app.config import Settings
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
    monkeypatch.setattr(retriever, "_embeddings", lambda: embeddings)
    monkeypatch.setattr(retriever, "_resources", lambda: store)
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


@pytest.mark.parametrize(
    "sources", [["asvs"], ["cheatsheets"], ["asvs", "cheatsheets"]]
)
def test_native_mmr_matches_adapter_order_and_documents(store, sources) -> None:
    plan = make_plan(sources, SearchMode.MMR, 4)
    expected = store.max_marginal_relevance_search(
        "Test query",
        k=4,
        fetch_k=20,
        lambda_mult=0.5,
        filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.source", match=models.MatchAny(any=sources)
                )
            ]
        ),
    )
    store.client.get_collection = Mock(
        side_effect=AssertionError("Unexpected validation")
    )
    store.embeddings.embed_documents = Mock(
        side_effect=AssertionError("Unexpected dummy embedding")
    )
    store.client.query_points = Mock(wraps=store.client.query_points)

    docs = retriever.execute_plan(plan, "Test query")

    assert len(docs) == 4
    assert docs == expected
    assert {doc.metadata["source"] for doc in docs}.issubset(sources)
    assert all(doc.metadata["_collection_name"] == retriever.COLLECTION for doc in docs)
    store.client.query_points.assert_called_once()
    kwargs = store.client.query_points.call_args.kwargs
    assert kwargs["query"] == models.NearestQuery(
        nearest=store.embeddings.embed_query("Test query"),
        mmr=models.Mmr(candidates_limit=20, diversity=0.5),
    )
    assert kwargs["query_filter"].must[0].match.any == sources
    assert (kwargs["using"], kwargs["limit"]) == ("", 4)
    assert kwargs["with_payload"] is True and kwargs["with_vectors"] is False
    store.client.get_collection.assert_not_called()
    store.embeddings.embed_documents.assert_not_called()


@pytest.fixture
def initialization(monkeypatch):
    client = Mock()
    client.get_collection.return_value.config.params.vectors = models.VectorParams(
        size=384, distance=models.Distance.COSINE
    )
    build_client = Mock(return_value=client)
    embeddings = TestEmbeddings()
    monkeypatch.setattr(retriever, "load_embeddings", Mock(return_value=embeddings))
    monkeypatch.setattr(retriever, "QdrantClient", build_client)
    retriever._embeddings.cache_clear()
    retriever._resources.cache_clear()
    yield client, build_client
    retriever._resources.cache_clear()
    retriever._embeddings.cache_clear()


@pytest.mark.parametrize(
    ("url", "pool"),
    [
        ("http://127.0.0.1:6333", True),
        ("http://127.0.0.2:6333", True),
        ("http://localhost:6333", True),
        ("http://[::1]:6333", True),
        ("http://qdrant:6333", False),
        ("https://remote.example:6333", False),
    ],
)
def test_resource_init_validates_once_and_preserves_endpoint(
    initialization, monkeypatch, url, pool
) -> None:
    client, build_client = initialization
    settings = Settings(qdrant_url=url)
    monkeypatch.setattr(retriever, "Settings", lambda: settings)

    resources = retriever._resources()
    assert retriever._resources() is resources
    client.get_collection.assert_called_once_with(retriever.COLLECTION)
    build_client.assert_called_once()
    assert build_client.call_args.kwargs["url"] == str(settings.qdrant_url)
    limits = build_client.call_args.kwargs["limits"]
    if pool:
        assert limits.max_connections == limits.max_keepalive_connections == 10
    else:
        assert limits is None


@pytest.mark.parametrize(
    "vectors",
    [
        None,
        {"other": models.VectorParams(size=384, distance=models.Distance.COSINE)},
        models.VectorParams(size=128, distance=models.Distance.COSINE),
        models.VectorParams(size=384, distance=models.Distance.DOT),
    ],
)
def test_misconfigured_collection_fails_before_search(initialization, vectors) -> None:
    client, _ = initialization
    client.get_collection.return_value.config.params.vectors = vectors

    with pytest.raises(retriever.RetrievalError, match="Document retrieval failed"):
        retriever.execute_plan(make_plan(["asvs"]), "Test query")

    client.query_points.assert_not_called()
    client.close.assert_called_once()
    assert retriever._resources.cache_info().currsize == 0


def test_native_mmr_backend_error_and_result_guard(store) -> None:
    plan = make_plan(["asvs"], SearchMode.MMR)
    query_points = Mock(return_value=SimpleNamespace(points=[]))
    store.client.query_points = query_points
    assert retriever.execute_plan(plan, "Test query") == []

    query_points.return_value.points = [
        models.ScoredPoint(
            id=6,
            version=0,
            score=0.5,
            payload={"metadata": {"source": "cheatsheets"}},
        )
    ]
    with pytest.raises(retriever.RetrievalError, match="did not match"):
        retriever.execute_plan(plan, "Test query")

    query_points.side_effect = ReadTimeout("private error")
    with pytest.raises(
        retriever.RetrievalError, match="^Document retrieval failed\\.$"
    ) as raised:
        retriever.execute_plan(plan, "Test query")
    assert raised.value.__suppress_context__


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


def test_over_budget_query_is_rejected_before_collection_access(initialization) -> None:
    _, build_client = initialization
    with pytest.raises(retriever.QueryTooLongError):
        retriever.execute_plan(make_plan(["asvs"]), "word " * 255)
    build_client.assert_not_called()
