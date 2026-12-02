"""Read a parity payload from stdin. Run inside the deployed API container."""

import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean, median, quantiles, stdev
from time import perf_counter
from unittest.mock import patch
from urllib.request import urlopen

from qdrant_client import QdrantClient

from app.models.plan import Plan, QueryType, SearchMode
from app.retriever import retriever


def source_hash() -> str:
    return sha256(Path(retriever.__file__).read_bytes()).hexdigest()


def main() -> None:
    data = json.load(sys.stdin)
    actual_source = source_hash()
    if actual_source != data["retriever_sha256"]:
        raise ValueError("The running image contains different retriever source.")
    with urlopen("http://127.0.0.1:8000/health", timeout=3) as response:
        health = response.status
        if health != 200 or json.load(response) != {"status": "ok"}:
            raise ValueError("The API health check failed.")

    expected = data["baseline"]["ranks"]
    actual = {}
    times = defaultdict(list)
    calls = Counter()
    orig_get = QdrantClient.get_collection
    orig_query = QdrantClient.query_points

    def get_collection(self, *args, **kwargs):
        calls["collection_validation"] += 1
        return orig_get(self, *args, **kwargs)

    def query_points(self, *args, **kwargs):
        mmr = getattr(kwargs["query"], "mmr", None)
        calls["mmr_posts" if mmr else "similarity_posts"] += 1
        if kwargs["with_vectors"] is not False or kwargs["with_payload"] is not True:
            raise ValueError("Retrieval must request payload without returned vectors.")
        if mmr and (mmr.candidates_limit, mmr.diversity) != (20, 0.5):
            raise ValueError("Native MMR settings differ.")
        return orig_query(self, *args, **kwargs)

    def plan(mode, scope, depth):
        return Plan(
            query_type=QueryType.POLICY,
            doc_subset=scope,
            top_k=depth,
            search_mode=mode,
            created_at=datetime(1970, 1, 1, tzinfo=UTC),
        )

    with (
        patch.object(QdrantClient, "get_collection", get_collection),
        patch.object(QdrantClient, "query_points", query_points),
    ):
        started = perf_counter()
        retriever.execute_plan(
            plan(SearchMode.SIMILARITY, ["asvs"], 3), data["questions"][0]["question"]
        )
        warmup_ms = (perf_counter() - started) * 1000
        for question, mode, scope, depth in product(
            data["questions"],
            (SearchMode.SIMILARITY, SearchMode.MMR),
            (["asvs"], ["cheatsheets"], ["asvs", "cheatsheets"]),
            (3, 5, 8),
        ):
            started = perf_counter()
            docs = retriever.execute_plan(
                plan(mode, scope, depth), question["question"]
            )
            times[mode.value].append((perf_counter() - started) * 1000)
            key = "/".join((question["id"], mode.value, ",".join(scope), str(depth)))
            actual[key] = [
                [d.metadata["chunk_id"], d.id, d.page_content, d.metadata] for d in docs
            ]

    ranks = {key: [doc[0] for doc in docs] for key, docs in actual.items()}
    mismatches = sorted(
        key
        for key in ranks.keys() | expected.keys()
        if ranks.get(key) != expected.get(key)
    )
    doc_digest = sha256(
        json.dumps(actual, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if mismatches or doc_digest != data["baseline"]["docs"]:
        raise ValueError(
            f"Retrieval differs from baseline. Ordered ID mismatch keys: {mismatches}"
        )
    if calls != {"collection_validation": 1, "mmr_posts": 225, "similarity_posts": 226}:
        raise ValueError(f"Unexpected request counts: {dict(calls)}")
    print(
        json.dumps(
            {
                "health_http": health,
                "retriever_sha256": actual_source,
                "rank_cases": len(actual),
                "document_sha256": doc_digest,
                "requests_including_warmup": calls,
                "warmup_ms": warmup_ms,
                "retrieval_ms": {
                    mode: {
                        "n": len(rows),
                        "mean": mean(rows),
                        "median": median(rows),
                        "p95": quantiles(rows, n=20, method="inclusive")[18],
                        "sd": stdev(rows),
                    }
                    for mode, rows in times.items()
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
