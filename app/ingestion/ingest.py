import argparse
import json
import logging
import re
from collections import Counter
from collections.abc import Callable, Iterator
from itertools import batched
from math import isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter
from urllib.parse import quote
from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from qdrant_client import QdrantClient, models

from app.config import Settings
from app.ingestion.corpus import (
    CORPORA,
    CORPUS_ROOT,
    Corpus,
    CorpusError,
    discover_files,
    verify_checkout,
)
from app.request_limits import check_deadline

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_CACHE = CORPUS_ROOT.parents[1] / ".cache" / "pretrieve" / "huggingface"
VECTOR_DIMENSION = 384
COLLECTION = "pretrieve_docs"
SOURCE_FIELD = "metadata.source"
CHUNK_TOKENS = 250
OVERLAP_TOKENS = 50
HEADERS = [("#" * level, f"h{level}") for level in range(1, 7)]
LINE_MARKER = re.compile(r" ␞(\d+)␟[ \t]*$", re.MULTILINE)
LOGGER = logging.getLogger(__name__)


class IngestionError(RuntimeError):
    pass


def log_event(event: str, **fields: object) -> None:
    LOGGER.info(json.dumps({"event": event, **fields}))


def validate_vectors(vectors: list[list[float]], expected_count: int) -> None:
    if len(vectors) != expected_count:
        raise IngestionError("The model returned an unexpected number of vectors.")
    if any(
        len(vector) != VECTOR_DIMENSION or not all(isfinite(value) for value in vector)
        for vector in vectors
    ):
        raise IngestionError("Expected finite 384-dimensional embedding vectors.")


class CorpusEmbeddings(HuggingFaceEmbeddings):
    def embed_query(self, text: str) -> list[float]:
        vector = super().embed_query(text)
        check_deadline()
        return vector

    @property
    def max_sequence_length(self) -> int:
        return self._client.max_seq_length

    @property
    def special_tokens(self) -> int:
        return self._client.tokenizer.num_special_tokens_to_add(pair=False)

    def token_count(self, text: str) -> int:
        # Match the normalization in HuggingFaceEmbeddings before counting WordPieces.
        return len(
            self._client.tokenizer.encode(
                text.replace("\n", " "),
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if any(
            self.token_count(text) + self.special_tokens > self.max_sequence_length
            for text in texts
        ):
            raise IngestionError("A chunk exceeds the embedding model input limit.")
        vectors = super().embed_documents(texts)
        validate_vectors(vectors, len(texts))
        return vectors


def load_embeddings(batch_size: int, *, local_only: bool = False) -> CorpusEmbeddings:
    embeddings = CorpusEmbeddings(
        model_name=MODEL_ID,
        cache_folder=str(MODEL_CACHE),
        model_kwargs={
            "device": "cpu",
            "revision": MODEL_REVISION,
            "trust_remote_code": False,
            "token": False,
            "local_files_only": local_only,
            "model_kwargs": {"use_safetensors": True},
        },
        encode_kwargs={"batch_size": batch_size, "normalize_embeddings": True},
    )
    model_dimension = embeddings._client.get_embedding_dimension()
    if model_dimension != VECTOR_DIMENSION:
        raise IngestionError(
            f"Expected embedding dimension {VECTOR_DIMENSION}, got {model_dimension}."
        )
    return embeddings


def markdown_sections(text: str) -> Iterator[tuple[str, dict[str, str]]]:
    lines = text.split("\n")
    # Recover original line spans after the header splitter normalizes whitespace.
    marked = "\n".join(
        f"{line} ␞{number}␟" if line.strip() else line
        for number, line in enumerate(lines)
    )
    splitter = MarkdownHeaderTextSplitter(HEADERS, strip_headers=False)
    for section in splitter.split_text(marked):
        numbers = LINE_MARKER.findall(section.page_content)
        if numbers:
            metadata = {
                key: LINE_MARKER.sub("", value)
                for key, value in section.metadata.items()
                if LINE_MARKER.sub("", value)
            }
            yield "\n".join(lines[int(numbers[0]) : int(numbers[-1]) + 1]), metadata


def chunk_file(
    text: str,
    corpus: Corpus,
    relative: str,
    splitter: RecursiveCharacterTextSplitter,
) -> Iterator[Document]:
    for section_index, (section, headings) in enumerate(markdown_sections(text)):
        section_title = next(reversed(headings.values()), Path(relative).stem)
        for chunk_index, chunk in enumerate(splitter.split_text(section)):
            if not chunk.strip():
                continue
            chunk_id = str(
                uuid5(
                    NAMESPACE_URL,
                    json.dumps(
                        [corpus.source, relative, section_index, chunk_index, chunk]
                    ),
                )
            )
            yield Document(
                id=chunk_id,
                page_content=chunk,
                metadata={
                    "source": corpus.source,
                    "file": relative,
                    "section_title": section_title,
                    "headings": headings,
                    "chunk_id": chunk_id,
                    "source_revision": corpus.revision,
                    "source_url": f"{corpus.url}/blob/{corpus.revision}/{quote(relative)}",
                    "license": corpus.license,
                },
            )


def load_chunks(
    root: Path,
    length: Callable[[str], int],
    chunk_size: int,
    token_limit: int,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=OVERLAP_TOKENS,
        length_function=length,
        strip_whitespace=False,
    )
    result = []
    for corpus in CORPORA:
        directory = root / corpus.source
        files, excluded = discover_files(directory, corpus)
        source_chunks = []
        skipped = 0
        for path in files:
            relative = path.relative_to(directory).as_posix()
            try:
                text = path.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeError) as error:
                raise IngestionError(
                    f"Could not read {corpus.source}/{relative} as UTF-8 ({type(error).__name__})."
                ) from error
            chunks = list(chunk_file(text, corpus, relative, splitter))
            if not chunks:
                skipped += 1
                log_event("file_skipped_empty", source=corpus.source, file=relative)
            source_chunks.extend(chunks)
        if not source_chunks:
            raise IngestionError(f"Corpus {corpus.source} contains no usable Markdown.")
        lengths = [length(chunk.page_content) for chunk in source_chunks]
        if max(lengths) > token_limit:
            raise IngestionError(
                f"A chunk in {corpus.source} exceeds the model token limit."
            )
        log_event(
            "corpus_chunked",
            source=corpus.source,
            path=str(directory),
            revision=corpus.revision,
            files_discovered=len(files) + excluded,
            files_excluded=excluded,
            files_processed=len(files) - skipped,
            files_skipped=skipped,
            chunks=len(source_chunks),
            min_tokens=min(lengths),
            max_tokens=max(lengths),
            mean_tokens=round(mean(lengths), 2),
        )
        result.extend(source_chunks)
    return result


def ensure_collection(client: QdrantClient) -> None:
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(
                size=VECTOR_DIMENSION, distance=models.Distance.COSINE
            ),
        )
    info = client.get_collection(COLLECTION)
    params = info.config.params
    vectors = params.vectors
    if (
        not isinstance(vectors, models.VectorParams)
        or vectors.size != VECTOR_DIMENSION
        or vectors.distance != models.Distance.COSINE
        or params.sparse_vectors
    ):
        raise IngestionError(
            f"{COLLECTION} must have one unnamed 384-dimensional cosine vector."
        )
    source_index = info.payload_schema.get(SOURCE_FIELD)
    if source_index is None:
        client.create_payload_index(
            COLLECTION, SOURCE_FIELD, models.PayloadSchemaType.KEYWORD, wait=True
        )
    elif source_index.data_type != models.PayloadSchemaType.KEYWORD:
        raise IngestionError(f"{SOURCE_FIELD} must use a keyword payload index.")


def existing_point_ids(client: QdrantClient) -> set[str | int]:
    ids = set()
    offset = None
    while True:
        points, offset = client.scroll(
            COLLECTION, offset=offset, limit=512, with_payload=False, with_vectors=False
        )
        ids.update(point.id for point in points)
        if offset is None:
            return ids


def index_chunks(
    client: QdrantClient,
    embeddings: Embeddings,
    chunks: list[Document],
    batch_size: int,
    *,
    rebuild: bool = False,
) -> int:
    ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    expected = set(ids)
    if not expected or len(expected) != len(ids):
        raise IngestionError("Expected a nonempty corpus with unique chunk IDs.")
    ensure_collection(client)
    stale = existing_point_ids(client) - expected
    if stale and not rebuild:
        raise IngestionError(
            f"{COLLECTION} has {len(stale)} stale points. Use --rebuild to prune them."
        )
    store = QdrantVectorStore(
        client, COLLECTION, embedding=embeddings, validate_collection_config=False
    )
    indexed = 0
    for batch in batched(chunks, batch_size):
        batch_ids = [chunk.metadata["chunk_id"] for chunk in batch]
        stored = store.add_documents(
            list(batch), ids=batch_ids, batch_size=batch_size, wait=True
        )
        if stored != batch_ids:
            raise IngestionError("Qdrant did not return all expected point IDs.")
        indexed += len(batch)
        log_event("batch_indexed", indexed=indexed, total=len(chunks))
    for batch in batched(stale, batch_size):
        update = client.delete(COLLECTION, list(batch), wait=True)
        if update.status != models.UpdateStatus.COMPLETED:
            raise IngestionError("Qdrant did not complete stale point removal.")
    actual = existing_point_ids(client)
    if actual != expected:
        raise IngestionError(f"{COLLECTION} does not contain the expected point IDs.")
    return len(actual)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Index the pinned OWASP corpus in Qdrant."
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Prune stale points after upserting the current corpus.",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    LOGGER.setLevel(logging.INFO)
    start = perf_counter()
    stage = "corpus"
    try:
        for corpus in CORPORA:
            verify_checkout(CORPUS_ROOT / corpus.source, corpus)
        stage = "embedding_model"
        embeddings = load_embeddings(args.batch_size)
        token_limit = embeddings.max_sequence_length - embeddings.special_tokens
        chunk_size = min(CHUNK_TOKENS, token_limit)
        log_event(
            "model_ready",
            model=MODEL_ID,
            revision=MODEL_REVISION,
            dimension=VECTOR_DIMENSION,
            max_sequence_length=embeddings.max_sequence_length,
            special_tokens=embeddings.special_tokens,
            chunk_tokens=chunk_size,
            overlap_tokens=OVERLAP_TOKENS,
            batch_size=args.batch_size,
        )
        stage = "chunking"
        chunks = load_chunks(
            CORPUS_ROOT, embeddings.token_count, chunk_size, token_limit
        )
        stage = "indexing"
        client = QdrantClient(url=str(Settings().qdrant_url), timeout=30)
        try:
            points = index_chunks(
                client, embeddings, chunks, args.batch_size, rebuild=args.rebuild
            )
        finally:
            client.close()
    except Exception as error:
        details = (
            str(error)
            if isinstance(error, (IngestionError, CorpusError))
            else type(error).__name__
        )
        LOGGER.error(
            json.dumps({"event": "ingestion_failed", "stage": stage, "error": details})
        )
        return 1
    log_event(
        "ingestion_complete",
        collection=COLLECTION,
        points=points,
        chunks_by_source=dict(Counter(chunk.metadata["source"] for chunk in chunks)),
        elapsed_seconds=round(perf_counter() - start, 2),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
