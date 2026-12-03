"""Build a local candidate pool with the same retrieval methods as the pilot."""

import argparse
import json
import os
import re
from collections import Counter
from collections.abc import Callable
from hashlib import sha256
from math import log
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

from httpx import Limits
from pydantic import Field, FiniteFloat, model_validator
from qdrant_client import QdrantClient, models

from app.ingestion.ingest import COLLECTION, MODEL_ID, MODEL_REVISION, SOURCE_FIELD
from app.retriever.retriever import MMR_DIVERSITY, MMR_FETCH_K
from eval.evidence_mapping import digest
from eval.evidence_schema import SHA256, DocumentRef, Identifier, NonBlank, Spec
from eval.run_evidence import (
    collection_snapshot,
    json_bytes,
    load_input,
    retrieval_runtime,
)

DEPTH = 10
METHODS = ("sim", "mmr", "bm25", "asvs_sim", "cheatsheets_sim")
SOURCES = {"asvs_sim": "asvs", "cheatsheets_sim": "cheatsheets"}
TOKEN_PATTERN = re.compile(r"\b\w+\b")
K1 = 1.5
B = 0.75
EPSILON = 0.25


def words(text):
    return TOKEN_PATTERN.findall(text.casefold())


class BM25:
    """Pilot Okapi scores. Score ties are ordered by ascending chunk ID."""

    def __init__(self, points, *, tokenize: Callable[[str], list[str]] = words):
        self.tokenize = tokenize
        self.counts = {
            key: Counter(tokenize(p["page_content"])) for key, p in points.items()
        }
        frequencies = Counter(
            word for counts in self.counts.values() for word in counts
        )
        if not frequencies:
            raise ValueError("BM25 requires at least one indexed word.")
        n = len(points)
        self.idf = {
            word: log((n - df + 0.5) / (df + 0.5)) for word, df in frequencies.items()
        }
        floor = EPSILON * sum(self.idf.values()) / len(self.idf)
        self.idf = {
            word: score if score >= 0 else floor for word, score in self.idf.items()
        }
        sizes = {key: counts.total() for key, counts in self.counts.items()}
        average = sum(sizes.values()) / n
        self.norm = {
            key: K1 * (1 - B + B * size / average) for key, size in sizes.items()
        }

    def search(self, query: str, *, depth: int = DEPTH) -> list[tuple[str, float]]:
        if depth < 1:
            raise ValueError("BM25 depth must be positive.")
        terms = Counter(word for word in self.tokenize(query) if word in self.idf)
        scores = {
            key: sum(
                count
                * self.idf[word]
                * frequency
                * (K1 + 1)
                / (frequency + self.norm[key])
                for word, count in terms.items()
                if (frequency := counts[word])
            )
            for key, counts in self.counts.items()
        }
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:depth]


def settings() -> dict:
    return {
        "methods": list(METHODS),
        "collection": COLLECTION,
        "vector_name": "",
        "distance": "cosine",
        "depth": DEPTH,
        "source_field": SOURCE_FIELD,
        "source_filters": SOURCES,
        "dense_unfiltered": ["sim", "mmr"],
        "mmr": {"candidate_limit": MMR_FETCH_K, "diversity": MMR_DIVERSITY},
        "bm25": {
            "pattern": TOKEN_PATTERN.pattern,
            "casefold": True,
            "normalization": "Unicode casefold only",
            "k1": K1,
            "b": B,
            "negative_idf_floor": "0.25 * average_idf",
            "repeated_query_terms": "count each occurrence",
            "unmatched_documents": "zero score, eligible for top ten",
            "ties": "ascending chunk UUID",
        },
    }


def read_points(client, collection):
    points = {}
    offset = None
    while True:
        rows, offset = client.scroll(
            collection, limit=256, offset=offset, with_payload=True
        )
        for row in rows:
            points[str(row.id)] = row.payload
        if offset is None:
            return points


def rank(client, index, embed, method, text):
    if method == "bm25":
        return index.search(text)
    vector = embed.embed_query(text)
    query = (
        models.NearestQuery(
            nearest=vector,
            mmr=models.Mmr(candidates_limit=MMR_FETCH_K, diversity=MMR_DIVERSITY),
        )
        if method == "mmr"
        else vector
    )
    source_filter = (
        models.Filter(
            must=[
                models.FieldCondition(
                    key=SOURCE_FIELD, match=models.MatchValue(value=SOURCES[method])
                )
            ]
        )
        if method in SOURCES
        else None
    )
    return [
        (str(point.id), point.score)
        for point in client.query_points(
            COLLECTION,
            query=query,
            using="",
            query_filter=source_filter,
            limit=DEPTH,
            with_vectors=False,
            with_payload=True,
        ).points
    ]


class PoolRequest(Spec):
    split: Literal["dev", "test"]
    questions: Annotated[dict[Identifier, NonBlank], Field(min_length=1)]
    collection_sha256: SHA256


class Candidate(Spec):
    id: Identifier
    document: DocumentRef
    content_sha256: SHA256
    tokens: Annotated[int, Field(strict=True, ge=0)]
    score: FiniteFloat


class Pool(Spec):
    version: Literal[1] = 1
    request: PoolRequest
    rankings: dict[Identifier, dict[str, list[Candidate]]]
    provenance: dict

    @model_validator(mode="after")
    def check_rankings(self):
        if self.rankings.keys() != self.request.questions.keys():
            raise ValueError("Pool rankings must cover exactly the requested queries.")
        sources = {}
        for methods in self.rankings.values():
            if methods.keys() != set(METHODS):
                raise ValueError("Pool is missing a retrieval method.")
            for method, ranking in methods.items():
                if len(ranking) > DEPTH or len({c.id for c in ranking}) != len(ranking):
                    raise ValueError("Pool ranking exceeds depth or repeats a chunk.")
                if method == "bm25" and ranking != sorted(
                    ranking, key=lambda c: (-c.score, c.id)
                ):
                    raise ValueError(
                        "BM25 ranking does not follow score and chunk-ID ordering."
                    )
                for candidate in ranking:
                    source = SOURCES.get(method)
                    if source and candidate.document.source != source:
                        raise ValueError("Candidate violates the source restriction.")
                    identity = (
                        candidate.document,
                        candidate.content_sha256,
                        candidate.tokens,
                    )
                    if sources.setdefault(candidate.id, identity) != identity:
                        raise ValueError("Candidate identity differs across rankings.")
        return self


def build_pool(request, client, embed):
    points = read_points(client, COLLECTION)
    index = BM25(points)
    rankings = {}
    for qid, question in sorted(request.questions.items()):
        if (
            embed.token_count(question) + embed.special_tokens
            > embed.max_sequence_length
        ):
            raise ValueError(f"Question {qid} exceeds the embedder limit.")
        rankings[qid] = methods = {}
        for method in METHODS:
            methods[method] = []
            for key, score in rank(client, index, embed, method, question):
                payload = points[key]
                meta = payload["metadata"]
                content = payload["page_content"]
                methods[method].append(
                    Candidate(
                        id=key,
                        document=DocumentRef(
                            source=meta["source"],
                            path=meta["file"],
                            revision=meta["source_revision"],
                        ),
                        content_sha256=digest(content),
                        tokens=embed.token_count(content),
                        score=score,
                    )
                )
    return Pool(
        request=request,
        rankings=rankings,
        provenance={
            "retrieval_settings": settings(),
            "payload_sha256": sha256(json_bytes(points)).hexdigest(),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new pool output path.")
    raw, request_hash = load_input(args.request)
    request = PoolRequest.model_validate(raw)
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
    )

    from app.config import Settings
    from app.retriever.retriever import _embeddings

    client = QdrantClient(
        url=str(Settings().qdrant_url),
        timeout=10,
        check_compatibility=False,
        limits=Limits(max_connections=10, max_keepalive_connections=10),
    )
    try:
        snapshot = collection_snapshot(client, COLLECTION)
        if snapshot["sha256"] != request.collection_sha256:
            raise ValueError("Pool request and collection fingerprints differ.")
        start = perf_counter()
        embed = _embeddings()
        embed.embed_query("Application security control documentation")
        warmup = (perf_counter() - start) * 1000
        pool = build_pool(request, client, embed)
        if collection_snapshot(client, COLLECTION) != snapshot:
            raise ValueError("Collection changed during pool construction.")
    finally:
        client.close()
    pool.provenance.update(
        snapshot=snapshot,
        request_sha256=request_hash,
        model=MODEL_ID,
        model_revision=MODEL_REVISION,
        runtime=retrieval_runtime(),
        embedding_warmup_ms=warmup,
        code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(pool.model_dump(mode="json"), stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
