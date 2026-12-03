"""Capture only the new or replacement questions for the frozen dataset release."""

import argparse
import os
from pathlib import Path

from httpx import Limits
from qdrant_client import QdrantClient

from app.config import Settings
from app.ingestion.ingest import COLLECTION, MODEL_ID, MODEL_REVISION
from eval.candidate_pool import PoolRequest, build_pool, read_points
from eval.datasets.initial.build import CORPUS_ROOT, cache_source, read_json, write_json
from eval.datasets.initial.expansion.capture import compile_design, locate_chunks
from eval.datasets.initial.holdout60.capture import provenance_locator
from eval.run_evidence import collection_snapshot, retrieval_runtime

ROOT = Path(__file__).resolve().parent
RELEASE = ROOT / "frozen" / "v1"
PREVIOUS = {
    "dev": ROOT / "initial" / "expanded" / "dev",
    "holdout": ROOT / "initial" / "holdout60" / "package",
}
SPLITS = {"dev": "dev", "holdout": "test"}


def capture_one(name, client, embed, snapshot, points, read, inputs):
    queries, evidence = compile_design(
        name, {}, read_json(inputs / f"{name}-design.json"), read
    )
    parent = read_json(PREVIOUS[name] / "pool.json")
    if snapshot["sha256"] != parent["request"]["collection_sha256"]:
        raise ValueError(f"Active index differs from the {name} parent release.")
    pool = build_pool(
        PoolRequest(
            split=SPLITS[name],
            collection_sha256=snapshot["sha256"],
            questions={key: q["question"] for key, q in queries.items()},
        ),
        client,
        embed,
    )
    pool.provenance.update(
        snapshot=snapshot,
        model=MODEL_ID,
        model_revision=MODEL_REVISION,
        runtime=retrieval_runtime(),
        generated_query_ids=sorted(queries),
    )
    candidates = {
        c.id: c
        for methods in pool.rankings.values()
        for ranking in methods.values()
        for c in ranking
    }
    for key, candidate in candidates.items():
        if embed.token_count(points[key]["page_content"]) != candidate.tokens:
            raise ValueError(f"Tokenizer count drifted for {key}.")
    return {
        "design_queries": queries,
        "evidence": evidence,
        "pool": pool.model_dump(mode="json"),
        "locations": locate_chunks(
            points, candidates, evidence, read, provenance_locator(embed.token_count)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=RELEASE / "inputs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh capture path.")
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
    )

    import torch

    from app.retriever.retriever import _embeddings

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    read = cache_source(CORPUS_ROOT)
    client = QdrantClient(
        url=str(Settings().qdrant_url),
        timeout=10,
        check_compatibility=False,
        limits=Limits(max_connections=10, max_keepalive_connections=10),
    )
    try:
        snapshot = collection_snapshot(client, COLLECTION)
        embed = _embeddings()
        embed.embed_query("Application security controls")
        points = read_points(client, COLLECTION)
        captures = {
            name: capture_one(name, client, embed, snapshot, points, read, args.inputs)
            for name in SPLITS
        }
        if collection_snapshot(client, COLLECTION) != snapshot:
            raise ValueError("Index changed during capture.")
    finally:
        client.close()

    for name, capture in captures.items():
        folder = args.output / name
        folder.mkdir(parents=True)
        for key, value in capture.items():
            write_json(folder / f"{key}.json", value)
        print(
            name,
            len(capture["design_queries"]),
            "questions,",
            len(capture["locations"]),
            "source locations",
        )


if __name__ == "__main__":
    main()
