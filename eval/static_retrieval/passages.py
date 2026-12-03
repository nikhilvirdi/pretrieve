"""Source-backed passages shared by chunking, retrieval and evidence review."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.corpus import CORPORA, CORPUS_ROOT, discover_files, verify_checkout
from app.ingestion.ingest import (
    CHUNK_TOKENS,
    OVERLAP_TOKENS,
    chunk_file,
    markdown_sections,
)
from eval.evidence_mapping import canonical_source, digest, verified_span
from eval.evidence_schema import ChunkMapping, DocumentRef, Fragment, Span
from eval.static_retrieval.common import Development


@dataclass(frozen=True)
class Passage:
    id: str
    document: DocumentRef
    span: Span
    body: str
    heading: str
    prefix: str = ""

    @property
    def text(self) -> str:
        return self.prefix + self.body


def fit_context(
    ranking: Iterable[str],
    token_count: Callable[[str], int],
    depth: int,
    budget: int | None,
) -> list[str]:
    """Return the longest prefix of whole ranked passages within both limits."""
    selected = []
    cost = 0
    for point_id in islice(ranking, depth):
        cost += token_count(point_id)
        if budget is not None and cost > budget:
            break
        selected.append(point_id)
    return selected


def documents(root: Path = CORPUS_ROOT) -> Iterator[tuple[DocumentRef, str]]:
    for corpus in CORPORA:
        directory = root / corpus.source
        verify_checkout(directory, corpus)
        files, _ = discover_files(directory, corpus)
        for path in files:
            document = DocumentRef(
                source=corpus.source,
                revision=corpus.revision,
                path=path.relative_to(directory).as_posix(),
            )
            yield document, canonical_source(path.read_bytes())


def baseline_passages(
    sources: list[tuple[DocumentRef, str]],
    count: Callable[[str], int],
    *,
    size: int = CHUNK_TOKENS,
    overlap: int = OVERLAP_TOKENS,
) -> dict[str, Passage]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        length_function=count,
        strip_whitespace=False,
    )
    corpora = {item.source: item for item in CORPORA}
    passages = {}
    for document, text in sources:
        embedded = iter(
            chunk_file(text, corpora[document.source], document.path, splitter)
        )
        section_start = 0
        for section, _ in markdown_sections(text):
            section_at = text.index(section, section_start)
            section_start = section_at + len(section)
            next_start = 0
            for chunk in splitter.split_text(section):
                if not chunk.strip():
                    continue
                start = section.index(chunk, next_start)
                next_start = start + 1
                stored = next(embedded)
                if stored.page_content != chunk:
                    raise ValueError(
                        "Production chunk reconstruction disagrees with ingestion."
                    )
                point_id = stored.metadata["chunk_id"]
                span = Span(
                    start=section_at + start,
                    end=section_at + start + len(chunk),
                    sha256=digest(chunk),
                )
                passages[point_id] = Passage(
                    point_id, document, span, chunk, stored.metadata["section_title"]
                )
        if next(embedded, None) is not None:
            raise ValueError("Production reconstruction omitted at least one chunk.")
    return passages


def map_passages(
    passages: dict[str, Passage], dev: Development
) -> dict[str, ChunkMapping]:
    by_document = {}
    for clause_id, unit in dev.dataset.clause_units().items():
        key = (unit.document.source, unit.document.path)
        by_document.setdefault(key, {})[clause_id] = unit.clauses[clause_id]
    result = {}
    for point_id, passage in passages.items():
        document, span = passage.document, passage.span
        fragments = []
        for clause_id, clause in by_document.get(
            (document.source, document.path), {}
        ).items():
            start, end = max(span.start, clause.start), min(span.end, clause.end)
            if start < end:
                fragments.append(Fragment(clause=clause_id, start=start, end=end))
        result[point_id] = ChunkMapping(
            document=document, span=span, fragments=fragments
        )
    return result


def verify_baseline(
    passages: dict[str, Passage],
    dev: Development,
    sources: list[tuple[DocumentRef, str]],
) -> None:
    """Check all frozen mappings independently against the recreated index passages."""
    texts = {(document.source, document.path): body for document, body in sources}
    for point_id, mapping in dev.mappings.chunks.items():
        source = texts[mapping.document.source, mapping.document.path]
        passage = passages[point_id]
        if passage.document != mapping.document or passage.body != verified_span(
            source, mapping.span
        ):
            raise ValueError(
                f"Reconstructed production passage differs from frozen mapping: {point_id}."
            )
        if passage.span != mapping.span:
            # A repeated passage has an explicit, verified occurrence in the frozen mapping.
            passages[point_id] = Passage(
                point_id, passage.document, mapping.span, passage.body, passage.heading
            )
