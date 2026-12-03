from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from urllib.parse import quote

from langchain_core.documents import Document

from app.lexical.artifact import IndexUnavailable, open_artifact
from app.lexical.models import IndexPayload, Parent
from app.lexical.ranking import BM25, Ranking, term_statistics
from app.lexical.sources import CORPORA
from app.request_limits import check_deadline


@dataclass(frozen=True)
class RetrievalResult:
    documents: tuple[Document, ...]
    child_ranking: Ranking
    parent_ranking: Ranking
    tokens: int
    ranking_ms: float
    selection_ms: float


class LexicalRetriever:
    def __init__(self, payload: IndexPayload, version: str):
        self.config = payload.config
        self.version = version
        parents = {parent.id: parent for parent in payload.parents}
        mapping = {child.id: child.parent_id for child in payload.children}
        frequencies, total = term_statistics(payload.children)
        if (
            len(parents) != len(payload.parents)
            or len(mapping) != len(payload.children)
            or set(mapping.values()) != parents.keys()
            or any(
                len(dict(child.terms)) != len(child.terms) for child in payload.children
            )
            or any(
                parent.tokens > self.config.parent_target for parent in payload.parents
            )
            or tuple(frequencies.items()) != payload.document_frequencies
            or total != payload.total_terms
        ):
            raise IndexUnavailable(
                "The lexical index contains inconsistent references or statistics."
            )
        self.parents = MappingProxyType(parents)
        self.parent_by_child = MappingProxyType(mapping)
        self.index = BM25(payload.children, self.config)

    @classmethod
    def open(cls, path: Path) -> "LexicalRetriever":
        return cls(*open_artifact(path))

    def retrieve(self, question: str) -> RetrievalResult:
        if not question.strip():
            raise ValueError("Question must contain non-whitespace text.")
        began = perf_counter()
        children = self.index.search(question, self.config.candidate_children)
        ranked = perf_counter()
        check_deadline()
        parents: dict[str, float] = {}
        for key, score in children:
            parents.setdefault(self.parent_by_child[key], score)

        documents = []
        tokens = 0
        for key, score in islice(parents.items(), self.config.top_k):
            parent = self.parents[key]
            if tokens + parent.tokens > self.config.context_token_cap:
                break
            tokens += parent.tokens
            documents.append(self._document(parent, score))
        return RetrievalResult(
            tuple(documents),
            children,
            list(parents.items()),
            tokens,
            (ranked - began) * 1000,
            (perf_counter() - ranked) * 1000,
        )

    @staticmethod
    def _document(parent: Parent, score: float) -> Document:
        ref = parent.document
        corpus = next(corpus for corpus in CORPORA if corpus.source == ref.source)
        return Document(
            id=parent.id,
            page_content=parent.text,
            metadata={
                "chunk_id": parent.id,
                "source": ref.source,
                "file": ref.path,
                "source_revision": ref.revision,
                "section_title": parent.heading,
                "source_url": f"{corpus.url}/blob/{ref.revision}/{quote(ref.path)}",
                "license": corpus.license,
                "source_span": parent.span.model_dump(mode="json"),
                "context_tokens": parent.tokens,
                "score": score,
            },
        )
