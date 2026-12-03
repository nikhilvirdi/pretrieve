"""Read-only exact cosine search over isolated, file-backed experimental indexes."""

import os
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from qdrant_client import QdrantClient

from app.ingestion.ingest import COLLECTION, VECTOR_DIMENSION, CorpusEmbeddings
from eval.evidence_mapping import digest
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.common import checkpoint, read_checkpoint
from eval.static_retrieval.passages import Passage

Ranking = list[tuple[str, float]]
Matrix = NDArray[np.float32]


@dataclass(frozen=True)
class DenseIndex:
    ids: tuple[str, ...]
    vectors: Matrix

    def search(self, vector: list[float], depth: int) -> Ranking:
        scores = self.vectors @ np.asarray(vector, dtype=np.float32)
        # Rows are in ID order, so a stable sort makes ties reproducible.
        indices = np.argsort(-scores, kind="stable")[:depth]
        return [(self.ids[index], float(scores[index])) for index in indices]


def production_vectors(
    client: QdrantClient, passages: dict[str, Passage]
) -> Iterator[tuple[str, list[float]]]:
    offset = None
    seen = set()
    while True:
        hits, offset = client.scroll(
            COLLECTION, limit=256, offset=offset, with_payload=True, with_vectors=True
        )
        for hit in hits:
            point_id = str(hit.id)
            passage = passages[point_id]
            payload = hit.payload
            if payload is None or not isinstance(hit.vector, list) or point_id in seen:
                raise ValueError(
                    "Production snapshot contains a missing or duplicate point."
                )
            meta = payload["metadata"]
            if (
                payload["page_content"],
                meta["chunk_id"],
                meta["source"],
                meta["file"],
                meta["source_revision"],
                meta["section_title"],
            ) != (
                passage.body,
                passage.id,
                passage.document.source,
                passage.document.path,
                passage.document.revision,
                passage.heading,
            ):
                raise ValueError(
                    f"Production payload differs from recreated passage {point_id}."
                )
            seen.add(point_id)
            yield point_id, hit.vector
        if offset is None:
            break
    if seen != passages.keys():
        raise ValueError("Production snapshot and reconstructed index sizes differ.")


def save_matrix(path: Path, matrix: Matrix) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        np.save(stream, matrix, allow_pickle=False)
    try:
        if os.name == "nt":
            temporary.rename(path)
        else:
            os.link(temporary, path)
    except FileExistsError:
        existing = np.load(path, allow_pickle=False, mmap_mode="r")
        if (
            existing.shape != matrix.shape
            or existing.dtype != matrix.dtype
            or matrix_sha(existing) != matrix_sha(matrix)
        ):
            raise ValueError(
                f"Concurrent vector checkpoint differs: {path.name}."
            ) from None
    finally:
        temporary.unlink(missing_ok=True)


def matrix_sha(matrix: Matrix) -> str:
    return sha256(memoryview(matrix).cast("B")).hexdigest()


def open_index(
    path: Path,
    passages: dict[str, Passage],
    embed: CorpusEmbeddings,
    reusable: dict[str, Matrix],
    provenance: dict,
    *,
    frozen: dict[str, list[float]] | None = None,
) -> tuple[DenseIndex, dict]:
    ids = tuple(sorted(passages))
    texts = {key: passages[key].text for key in ids}
    names = {key: digest(text) for key, text in texts.items()}
    signature = content_fingerprint([provenance, list(names.items())])
    manifest_path = path / "manifest.json"
    vector_path = path / "vectors.npy"
    if manifest_path.exists():
        manifest = read_checkpoint(manifest_path)
        if manifest["index_input_sha256"] != signature:
            raise ValueError(f"Index {path.name} differs from its pinned inputs.")
        matrix = np.load(vector_path, allow_pickle=False, mmap_mode="r")
        if (
            matrix.shape != (len(ids), VECTOR_DIMENSION)
            or matrix_sha(matrix) != manifest["vectors_sha256"]
        ):
            raise ValueError(f"Index {path.name} has invalid vector contents.")
    else:
        started = perf_counter()
        novel = {}
        for key, name in names.items():
            if frozen is None and name not in reusable:
                novel.setdefault(name, texts[key])
        for batch_number, batch in enumerate(batched(sorted(novel), 256)):
            batch_path = (
                path / "batches" / f"{content_fingerprint([provenance, batch])}.npy"
            )
            if batch_path.exists():
                vectors = np.load(batch_path, allow_pickle=False)
            else:
                vectors = np.asarray(
                    embed.embed_documents([novel[key] for key in batch]),
                    dtype=np.float32,
                )
                save_matrix(batch_path, vectors)
            if (
                vectors.shape != (len(batch), VECTOR_DIMENSION)
                or not np.isfinite(vectors).all()
            ):
                raise ValueError(
                    f"Invalid vector checkpoint for {path.name} batch {batch_number}."
                )
            reusable.update(zip(batch, vectors, strict=True))
        values = (
            [frozen[key] for key in ids]
            if frozen is not None
            else [reusable[name] for name in names.values()]
        )
        matrix = np.ascontiguousarray(values, dtype=np.float32)
        if (
            matrix.shape != (len(ids), VECTOR_DIMENSION)
            or not np.isfinite(matrix).all()
        ):
            raise ValueError("Collection has invalid vectors.")
        save_matrix(vector_path, matrix)
        manifest = {
            "version": 1,
            "index_input_sha256": signature,
            "vectors_sha256": matrix_sha(matrix),
            "rows": len(ids),
            "vector_bytes": int(matrix.nbytes),
            "vector_file_bytes": vector_path.stat().st_size,
            "utf8_text_bytes": sum(len(text.encode()) for text in texts.values()),
            "identical_text_duplicates": len(ids) - len(set(names.values())),
            "corpus_rows": dict(
                Counter(passage.document.source for passage in passages.values())
            ),
            "new_embeddings": len(novel),
            "index_build_ms": (perf_counter() - started) * 1000,
        }
        checkpoint(manifest_path, manifest)
    reusable.update(zip(names.values(), matrix, strict=True))
    return DenseIndex(ids, matrix), manifest


def checked_embeddings(
    embeddings: CorpusEmbeddings, passages: dict[str, Passage]
) -> dict:
    count: Callable[[str], int] = embeddings.token_count
    max_tokens = embeddings.max_sequence_length - embeddings.special_tokens
    tokens = [count(item.text) for item in passages.values()]
    if not tokens or max(tokens) > max_tokens:
        raise ValueError(
            "An index input exceeds the encoder limit or the index is empty."
        )
    return {
        "max_content_tokens": max(tokens),
        "total_content_tokens": sum(tokens),
        "max_sequence_tokens": max_tokens + embeddings.special_tokens,
        "special_tokens": embeddings.special_tokens,
    }
