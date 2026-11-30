from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from app.ingestion.corpus import CORPORA, CorpusError, discover_files
from app.ingestion.ingest import (
    COLLECTION,
    SOURCE_FIELD,
    VECTOR_DIMENSION,
    IngestionError,
    chunk_file,
    ensure_collection,
    existing_point_ids,
    index_chunks,
    load_chunks,
    validate_vectors,
)

ASVS, CHEATSHEETS = CORPORA
VECTOR = [1.0, *([0.0] * (VECTOR_DIMENSION - 1))]


class FixedEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [VECTOR.copy() for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return VECTOR.copy()


@pytest.fixture
def qdrant(monkeypatch: pytest.MonkeyPatch) -> QdrantClient:
    client = QdrantClient(":memory:")
    monkeypatch.setattr(client, "create_payload_index", Mock())
    return client


@pytest.mark.parametrize(
    ("corpus", "included", "excluded"),
    [
        (
            ASVS,
            ["5.0/en/0x12-V3-Web.md", "5.0/en/0x10-V1-Encoding.md"],
            [
                "4.0/en/0x10-V1-Encoding.md",
                "5.0/fr/0x10-V1-Encoding.md",
                "5.0/en/0x94-Appendix-E_Contributors.md",
                "README.md",
            ],
        ),
        (
            CHEATSHEETS,
            ["cheatsheets/Z_Cheat_Sheet.md", "cheatsheets/A_Cheat_Sheet.md"],
            [
                "cheatsheets_draft/Draft_Cheat_Sheet.md",
                "cheatsheets/README.md",
                "templates/Template_Cheat_Sheet.md",
            ],
        ),
    ],
    ids=["asvs", "cheatsheets"],
)
def test_discovery_filters_markdown(tmp_path, corpus, included, excluded) -> None:
    for relative in included + excluded:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Example", encoding="utf-8")

    files, excluded_count = discover_files(tmp_path, corpus)

    assert [path.relative_to(tmp_path).as_posix() for path in files] == sorted(included)
    assert excluded_count == len(excluded)


def test_missing_or_empty_corpus(tmp_path: Path) -> None:
    with pytest.raises(CorpusError, match="Missing documentation directory"):
        discover_files(tmp_path, ASVS)
    docs = tmp_path / "asvs" / ASVS.markdown_root
    docs.mkdir(parents=True)
    with pytest.raises(CorpusError, match="No eligible Markdown"):
        discover_files(tmp_path / "asvs", ASVS)

    (docs / "0x10-V1-Example.md").write_text(" \n\n", encoding="utf-8")
    with pytest.raises(IngestionError, match="contains no usable Markdown"):
        load_chunks(tmp_path, len, 250, 254)


def test_heading_metadata_and_original_markdown() -> None:
    fence = chr(96) * 3
    text = (
        "# Example\n\nIntroductory text.\n\n## V6.1\n\n"
        "| 6.1.1 | Example requirement |\n\n"
        f"{fence}python\n    print('demo')\n# code comment\n{fence}"
    )
    relative = "5.0/en/0x15-V6-Authentication.md"
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000)
    chunks = list(chunk_file(text, ASVS, relative, splitter))
    intro, requirement = chunks
    assert intro.metadata["section_title"] == "Example"
    assert requirement.metadata["section_title"] == "V6.1"
    assert requirement.metadata["headings"] == {"h1": "Example", "h2": "V6.1"}
    assert requirement.metadata["source"] == "asvs"
    assert requirement.metadata["file"] == relative
    assert requirement.metadata["source_url"].endswith(f"/{ASVS.revision}/{relative}")
    assert requirement.page_content == text[text.index("## V6.1") :]
    assert all(doc.id == doc.metadata["chunk_id"] for doc in chunks)
    assert chunks == list(chunk_file(text, ASVS, relative, splitter))
    assert len({doc.id for doc in chunks}) == 2


def test_chunks_respect_token_budget_and_overlap() -> None:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=8,
        chunk_overlap=2,
        length_function=lambda text: len(text.split()),
        strip_whitespace=False,
    )
    text = " ".join(f"word{number}" for number in range(20))
    chunks = list(chunk_file(text, CHEATSHEETS, "cheatsheets/Example.md", splitter))
    words = [chunk.page_content.split() for chunk in chunks]

    assert len(words) > 1
    assert all(len(chunk) <= 8 for chunk in words)
    for first, second in zip(words, words[1:], strict=False):
        assert first[-2:] == second[:2]


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        ([], "unexpected number"),
        ([VECTOR[:-1]], "384-dimensional"),
        ([[float("nan"), *VECTOR[1:]]], "finite"),
        ([[float("inf"), *VECTOR[1:]]], "finite"),
    ],
)
def test_rejects_invalid_vectors(vectors: list[list[float]], message: str) -> None:
    with pytest.raises(IngestionError, match=message):
        validate_vectors(vectors, 1)
    validate_vectors([VECTOR], 1)


def test_collection_configuration(qdrant: QdrantClient) -> None:
    ensure_collection(qdrant)
    vectors = qdrant.get_collection(COLLECTION).config.params.vectors
    assert isinstance(vectors, models.VectorParams)
    assert (vectors.size, vectors.distance) == (384, models.Distance.COSINE)
    qdrant.create_payload_index.assert_called_once_with(
        COLLECTION, SOURCE_FIELD, models.PayloadSchemaType.KEYWORD, wait=True
    )


@pytest.mark.parametrize(
    ("size", "distance"),
    [(12, models.Distance.COSINE), (384, models.Distance.DOT)],
)
def test_rejects_incompatible_collection(
    qdrant: QdrantClient, size: int, distance: models.Distance
) -> None:
    qdrant.create_collection(
        COLLECTION, models.VectorParams(size=size, distance=distance)
    )
    with pytest.raises(IngestionError, match="384-dimensional cosine"):
        ensure_collection(qdrant)
    qdrant.create_payload_index.assert_not_called()


def test_idempotent_points_and_nested_source_filter(qdrant: QdrantClient) -> None:
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=0)
    documents = [
        *chunk_file("# ASVS\nFirst", ASVS, "5.0/en/example.md", splitter),
        *chunk_file("# Sheet\nSecond", CHEATSHEETS, "cheatsheets/example.md", splitter),
    ]
    embeddings = FixedEmbeddings()
    assert index_chunks(qdrant, embeddings, documents, 1) == 2
    first_ids = existing_point_ids(qdrant)
    assert index_chunks(qdrant, embeddings, documents, 2) == 2
    assert existing_point_ids(qdrant) == first_ids == {doc.id for doc in documents}

    for document in documents:
        source = document.metadata["source"]
        condition = models.FieldCondition(
            key=SOURCE_FIELD, match=models.MatchValue(value=source)
        )
        points = qdrant.query_points(
            COLLECTION,
            query=VECTOR,
            query_filter=models.Filter(must=[condition]),
            with_payload=True,
        ).points
        assert len(points) == 1
        assert points[0].payload == {
            "page_content": document.page_content,
            "metadata": document.metadata,
        }


def test_rebuild_prunes_only_after_success(
    qdrant: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=0)
    original = list(chunk_file("First", ASVS, "example.md", splitter))
    replacement = list(chunk_file("Second", ASVS, "example.md", splitter))
    embeddings = FixedEmbeddings()
    index_chunks(qdrant, embeddings, original, 1)
    with pytest.raises(IngestionError, match="stale points"):
        index_chunks(qdrant, embeddings, replacement, 1)

    with monkeypatch.context() as patch:
        patch.setattr(
            embeddings,
            "embed_documents",
            Mock(side_effect=RuntimeError("model failure")),
        )
        with pytest.raises(RuntimeError, match="model failure"):
            index_chunks(qdrant, embeddings, replacement, 1, rebuild=True)
    assert existing_point_ids(qdrant) == {original[0].id}

    assert index_chunks(qdrant, embeddings, replacement, 1, rebuild=True) == 1
    assert existing_point_ids(qdrant) == {replacement[0].id}
