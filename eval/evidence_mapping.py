import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from pathlib import Path

from langchain_core.documents import Document

from eval.evidence_schema import (
    ChunkManifest,
    Dataset,
    DocumentRef,
    Fragment,
    Interval,
    Span,
)


@dataclass(frozen=True)
class RankedChunk:
    id: str
    tokens: int
    fragments: tuple[Fragment, ...] = ()
    span: Interval | None = None


def digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def canonical_source(content: bytes) -> str:
    return content.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")


def pinned_reader(root: Path) -> Callable[[DocumentRef], bytes]:
    def read(document: DocumentRef) -> bytes:
        checkout = root / document.source
        if not (checkout / ".git").exists():
            raise ValueError(f"Missing Git checkout for {document.source}.")
        result = subprocess.run(
            [
                "git",
                "--no-optional-locks",
                "-C",
                str(checkout),
                "cat-file",
                "blob",
                f"{document.revision}:{document.path}",
            ],
            check=False,
            capture_output=True,
        )
        if result.returncode:
            raise ValueError(
                f"Missing pinned source blob for {document.source}/{document.path}."
            )
        return result.stdout

    return read


def verified_span(source: str, span: Span) -> str:
    text = source[span.start : span.end]
    if span.end > len(source) or digest(text) != span.sha256:
        raise ValueError("Source span is outside the document or its SHA-256 differs.")
    return text


def verify_mapping(
    dataset: Dataset,
    manifest: ChunkManifest,
    read_source: Callable[[DocumentRef], bytes],
) -> None:
    @cache
    def source(name: str, revision: str, path: str) -> str:
        return canonical_source(
            read_source(DocumentRef(source=name, revision=revision, path=path))
        )

    def read(document: DocumentRef) -> str:
        return source(document.source, document.revision, document.path)

    units = dataset.clause_units()
    anchors = set()
    for unit in dataset.evidence.values():
        text = read(unit.document)
        excerpt = verified_span(text, unit.span)
        if unit.asvs:
            row = (
                rf"^[ \t]*\|[ \t]*\*\*{re.escape(unit.asvs.identifier)}\*\*[ \t]*\|"
                rf"[^\n]+\|[ \t]*{unit.asvs.level}[ \t]*\|[ \t]*$"
            )
            if not re.search(row, excerpt, re.MULTILINE):
                raise ValueError(
                    "Evidence unit does not contain the declared ASVS row and level."
                )
        for clause in unit.clauses.values():
            verified_span(text, clause)
            anchor = (
                unit.document.source,
                unit.document.revision,
                unit.document.path,
                clause.start,
                clause.end,
            )
            if anchor in anchors:
                raise ValueError(
                    "An exact source anchor cannot have two clause identifiers."
                )
            anchors.add(anchor)

    for chunk in manifest.chunks.values():
        if dataset.sources.get(chunk.document.source) != chunk.document.revision:
            raise ValueError("Chunk mapping revision differs from its dataset pin.")
        verified_span(read(chunk.document), chunk.span)
        seen = set()
        for fragment in chunk.fragments:
            unit = units.get(fragment.clause)
            if (
                unit is None
                or unit.document != chunk.document
                or not chunk.span.contains(fragment)
                or not unit.clauses[fragment.clause].contains(fragment)
            ):
                raise ValueError(
                    "Explicit fragment is outside its chunk or source clause."
                )
            key = fragment.clause, fragment.start, fragment.end
            if key in seen:
                raise ValueError("Chunk has duplicate fragment mappings.")
            seen.add(key)
    for query in dataset.queries.values():
        positive = {
            clause
            for group in query.groups.values()
            for option in group.alternatives
            for clause in option.content | option.conditions
        }
        for chunk_id in query.irrelevant_chunks:
            chunk = manifest.chunks.get(chunk_id)
            if chunk is None or any(
                piece.clause in positive for piece in chunk.fragments
            ):
                raise ValueError(
                    "Explicit negative chunk lacks provenance or has positive evidence."
                )


def map_result(
    result: Document, manifest: ChunkManifest, count_tokens: Callable[[str], int]
) -> RankedChunk:
    metadata = result.metadata
    chunk_id = metadata.get("chunk_id")
    if not isinstance(chunk_id, str) or not chunk_id:
        raise ValueError("Retrieved document has no chunk ID.")
    text = result.page_content
    chunk = manifest.chunks.get(chunk_id)
    if chunk is not None and (
        (metadata.get("source"), metadata.get("source_revision"), metadata.get("file"))
        != (chunk.document.source, chunk.document.revision, chunk.document.path)
        or digest(text) != chunk.span.sha256
    ):
        raise ValueError(
            f"Retrieved chunk {chunk_id} differs from its verified mapping."
        )
    return RankedChunk(
        chunk_id,
        count_tokens(text),
        tuple(chunk.fragments) if chunk else (),
        chunk.span if chunk else None,
    )
