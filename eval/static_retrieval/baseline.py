"""Isolated static retrieval from pinned source checkouts using BM25 parent return."""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote

from langchain_core.documents import Document
from pydantic import Field

from app.ingestion.corpus import CORPORA, CORPUS_ROOT
from app.ingestion.ingest import MODEL_CACHE, MODEL_ID, MODEL_REVISION
from eval.candidate_pool import BM25, EPSILON, K1, B, words
from eval.evidence_schema import Spec
from eval.static_retrieval.chunking import Structured, expanded, structured_passages
from eval.static_retrieval.passages import Passage, documents, fit_context

CONFIG = Path(__file__).with_name("selected.json")
Positive = Annotated[int, Field(strict=True, ge=1)]


class StaticConfig(Spec):
    version: Literal[1]
    algorithm: Literal["bm25"]
    source_revisions: dict[str, str]
    tokenizer_model: str
    tokenizer_revision: str
    child_pack_target: Positive
    child_content_limit: Positive
    parent_target: Positive
    lexical_tokenizer: Literal["casefolded_words"]
    bm25_k1: float
    bm25_b: float
    bm25_negative_idf_fraction: float
    candidate_children: Positive
    top_k: Positive
    context_token_cap: Positive

    def verify(self) -> None:
        if self.source_revisions != {
            corpus.source: corpus.revision for corpus in CORPORA
        }:
            raise ValueError(
                "Static source revisions differ from the local corpus pins."
            )
        if (self.tokenizer_model, self.tokenizer_revision) != (
            MODEL_ID,
            MODEL_REVISION,
        ):
            raise ValueError("Static tokenizer differs from the verified MiniLM pin.")
        if (self.bm25_k1, self.bm25_b, self.bm25_negative_idf_fraction) != (
            K1,
            B,
            EPSILON,
        ):
            raise ValueError(
                "Static BM25 constants differ from the pilot implementation."
            )
        if not self.child_pack_target <= self.child_content_limit <= 254:
            raise ValueError("Static child lengths exceed the pinned encoder limit.")
        if (
            self.top_k > self.candidate_children
            or not self.child_content_limit
            <= self.parent_target
            <= self.context_token_cap
        ):
            raise ValueError("Invalid static retrieval depth or parent context limit.")


@dataclass(frozen=True)
class StaticResult:
    documents: list[Document]
    child_ranking: list[tuple[str, float]]
    parent_ranking: list[tuple[str, float]]


def open_tokenizer(
    config: StaticConfig, model_cache: Path = MODEL_CACHE
) -> Callable[[str], int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config.tokenizer_model,
        revision=config.tokenizer_revision,
        cache_dir=model_cache,
        local_files_only=True,
        trust_remote_code=False,
        token=False,
    )
    if (
        config.child_content_limit + tokenizer.num_special_tokens_to_add(pair=False)
        > 256
    ):
        raise ValueError(
            "The tokenizer and static configuration exceed the encoder limit."
        )

    @cache
    def count(text: str) -> int:
        return len(
            tokenizer.encode(
                text.replace("\n", " "),
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )
        )

    return count


def load_config(path: Path = CONFIG) -> StaticConfig:
    config = StaticConfig.model_validate_json(path.read_bytes())
    config.verify()
    return config


class StaticRetriever:
    """One fixed lexical retrieval route, completely local and independent of plan state."""

    def __init__(
        self, config: StaticConfig, structure: Structured, count: Callable[[str], int]
    ):
        config.verify()
        self.config = config
        self.parents = structure.parents
        self.parent_by_child = structure.parent_by_child
        self.tokens = {
            key: count(passage.text) for key, passage in self.parents.items()
        }
        self.index = BM25(
            {
                key: {"page_content": child.text}
                for key, child in structure.enriched.items()
            }
        )

    @classmethod
    def open(
        cls,
        corpus_root: Path = CORPUS_ROOT,
        config_path: Path = CONFIG,
        model_cache: Path = MODEL_CACHE,
    ) -> "StaticRetriever":
        config = load_config(config_path)
        count = open_tokenizer(config, model_cache)
        structure = structured_passages(
            list(documents(corpus_root)),
            count,
            target=config.child_pack_target,
            maximum=config.child_content_limit,
            parent_target=config.parent_target,
        )
        return cls(config, structure, count)

    def retrieve(self, question: str) -> StaticResult:
        if not question.strip():
            raise ValueError("Question must contain non-whitespace text.")
        if not any(term in self.index.idf for term in words(question)):
            return StaticResult([], [], [])
        children = self.index.search(question, depth=self.config.candidate_children)
        parents = expanded(children, self.parent_by_child)
        selected = fit_context(
            (key for key, _ in parents),
            self.tokens.__getitem__,
            self.config.top_k,
            self.config.context_token_cap,
        )
        scores = dict(parents)
        return StaticResult(
            [self._document(key, scores[key]) for key in selected], children, parents
        )

    def _document(self, key: str, score: float) -> Document:
        passage: Passage = self.parents[key]
        ref = passage.document
        corpus = next(corpus for corpus in CORPORA if corpus.source == ref.source)
        return Document(
            id=key,
            page_content=passage.text,
            metadata={
                "chunk_id": key,
                "source": ref.source,
                "file": ref.path,
                "source_revision": ref.revision,
                "section_title": passage.heading,
                "source_url": f"{corpus.url}/blob/{ref.revision}/{quote(ref.path)}",
                "license": corpus.license,
                "source_span": passage.span.model_dump(mode="json"),
                "context_tokens": self.tokens[key],
                "score": score,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--corpus", type=Path, default=CORPUS_ROOT)
    args = parser.parse_args()
    result = StaticRetriever.open(args.corpus).retrieve(args.question)
    print(
        json.dumps(
            [passage.model_dump(mode="json") for passage in result.documents], indent=2
        )
    )
