"""Static lexical retrieval, fusion and local cross-encoder ranking."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import file_digest
from math import isfinite
from pathlib import Path
from typing import Literal

from app.ingestion.ingest import MODEL_CACHE
from eval.candidate_pool import BM25, words
from eval.static_retrieval.index import DenseIndex, Ranking
from eval.static_retrieval.passages import Passage

IDENTIFIER = re.compile(r"(?<![\w.])v?(\d+\.\d+\.\d+)(?!\d|\.\d)", re.IGNORECASE)
RERANKER_ID = "cross-encoder/ms-marco-MiniLM-L2-v2"
RERANKER_REVISION = "1b5cd67b15209f24824c50370e0397743aa9b787"
RERANKER_SHA256 = "88f11fa671e11c53b5cfe88bb6594139ec4991eaf8cf6a10bd61c9abbc4f691a"
RERANKER_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "special_tokens_map.json",
)
PAIR_LIMIT = 512
RERANK_BATCH = 16


def identifier_tokens(text: str) -> list[str]:
    return words(text) + [
        f"asvs_req_{match[1].replace('.', '_')}" for match in IDENTIFIER.finditer(text)
    ]


def sorted_scores(scores: dict[str, float]) -> Ranking:
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def reciprocal_rank_fusion(*lists: Ranking, constant: int = 60) -> Ranking:
    if constant < 1:
        raise ValueError("RRF constant must be positive.")
    scores: dict[str, float] = {}
    for ranking in lists:
        if len({point_id for point_id, _ in ranking}) != len(ranking):
            raise ValueError("Duplicate point in an RRF input ranking.")
        for rank, (point_id, _) in enumerate(ranking, 1):
            scores[point_id] = scores.get(point_id, 0.0) + 1 / (constant + rank)
    return sorted_scores(scores)


def score_fusion(dense: Ranking, lexical: Ranking) -> Ranking:
    scores: dict[str, float] = {}
    for ranking in (dense, lexical):
        if not ranking:
            continue
        lower = min(score for _, score in ranking)
        upper = max(score for _, score in ranking)
        for point_id, value in ranking:
            normalized = (value - lower) / (upper - lower) if upper != lower else 1.0
            scores[point_id] = scores.get(point_id, 0.0) + 0.5 * normalized
    return sorted_scores(scores)


@dataclass(frozen=True)
class Method:
    algorithm: Literal["dense", "bm25", "hybrid", "rrf"]
    pool: int = 20
    identifiers: bool = False
    rrf_constant: int = 60
    rerank: int = 0

    def __post_init__(self):
        if self.algorithm not in ("dense", "bm25", "hybrid", "rrf"):
            raise ValueError("Unsupported retrieval algorithm.")
        if self.pool < 1 or not 0 <= self.rerank <= self.pool or self.rrf_constant < 1:
            raise ValueError("Invalid candidate pool, RRF constant or reranking depth.")

    @property
    def dense(self) -> bool:
        return self.algorithm != "bm25"

    @property
    def lexical(self) -> bool:
        return self.algorithm != "dense"


@dataclass(frozen=True)
class Reranker:
    count_pairs: Callable[[str, list[str]], Sequence[int]]
    predict: Callable[[list[tuple[str, str]]], Sequence[float]]
    input_limit: int = PAIR_LIMIT

    def rank(self, query: str, pairs: list[tuple[str, str]]) -> Ranking:
        if not pairs:
            return []
        documents = [body for _, body in pairs]
        lengths = self.count_pairs(query, documents)
        if len(lengths) != len(documents) or max(lengths) > self.input_limit:
            raise ValueError("Reranker pair would exceed its input limit.")
        scores = list(self.predict([(query, body) for body in documents]))
        if len(scores) != len(pairs) or not all(isfinite(score) for score in scores):
            raise ValueError("Reranker returned invalid scores.")
        # Preserve the starting rank on equal logits.
        return sorted(
            (
                (point_id, float(score))
                for (point_id, _), score in zip(pairs, scores, strict=True)
            ),
            key=lambda hit: -hit[1],
        )


def read_reranker(cache: Path = MODEL_CACHE) -> tuple[Reranker, dict]:
    from huggingface_hub import snapshot_download
    from sentence_transformers import CrossEncoder
    from torch.nn import Identity

    snapshot = Path(
        snapshot_download(
            RERANKER_ID,
            revision=RERANKER_REVISION,
            cache_dir=cache,
            local_files_only=True,
            token=False,
            allow_patterns=list(RERANKER_FILES),
        )
    )
    weights = snapshot / "model.safetensors"
    with weights.open("rb") as stream:
        signature = file_digest(stream, "sha256").hexdigest()
    if signature != RERANKER_SHA256:
        raise ValueError("Reranker weights differ from the pinned checksum.")
    model = CrossEncoder(
        str(snapshot),
        local_files_only=True,
        trust_remote_code=False,
        device="cpu",
        max_length=PAIR_LIMIT,
        activation_fn=Identity(),
        model_kwargs={"use_safetensors": True},
    )

    def count_pairs(query: str, texts: list[str]) -> list[int]:
        features = model.tokenizer(
            [query] * len(texts),
            text_pair=texts,
            add_special_tokens=True,
            truncation=False,
            verbose=False,
        )
        return [len(ids) for ids in features["input_ids"]]

    def predict(pairs: list[tuple[str, str]]):
        return model.predict(pairs, batch_size=RERANK_BATCH, show_progress_bar=False)

    return Reranker(count_pairs, predict), {
        "id": RERANKER_ID,
        "revision": RERANKER_REVISION,
        "weights_sha256": signature,
        "weights_bytes": weights.stat().st_size,
        "license": "Apache-2.0",
        "pair_limit": PAIR_LIMIT,
        "batch_size": RERANK_BATCH,
        "dtype": "float32",
        "scores": "raw logits",
    }


def lexical_index(passages: dict[str, Passage], *, identifiers: bool) -> BM25:
    return BM25(
        {
            point_id: {"page_content": passage.text}
            for point_id, passage in passages.items()
        },
        tokenize=identifier_tokens if identifiers else words,
    )


def retrieve_children(
    method: Method,
    question: str,
    vector: list[float] | None,
    dense: DenseIndex,
    lexical: BM25 | None,
) -> dict[str, Ranking]:
    if method.dense and vector is None:
        raise ValueError("Dense retrieval requires a query vector.")
    if method.lexical and lexical is None:
        raise ValueError("Lexical retrieval requires a BM25 index.")
    dense_ranks = dense.search(vector, method.pool) if method.dense else []
    lexical_ranks = (
        lexical.search(question, depth=method.pool) if method.lexical else []
    )
    match method.algorithm:
        case "dense":
            ranking = dense_ranks
        case "bm25":
            ranking = lexical_ranks
        case "hybrid":
            ranking = score_fusion(dense_ranks, lexical_ranks)
        case "rrf":
            ranking = reciprocal_rank_fusion(
                dense_ranks, lexical_ranks, constant=method.rrf_constant
            )
    return {"dense": dense_ranks, "lexical": lexical_ranks, "combined": ranking}
