"""Rescore the already-captured candidates with a token cap as the depth constraint."""

import argparse
from pathlib import Path

from eval.run_evidence import content_fingerprint
from eval.static_retrieval.chunk_compare import comparisons
from eval.static_retrieval.chunk_experiment import CANDIDATES, CONTROL, inventory
from eval.static_retrieval.common import (
    RESULTS,
    checkpoint,
    development,
    offline,
    read_checkpoint,
    replay_checkpoint,
)
from eval.static_retrieval.score import Review, Trial, analyze


def run(records: Path) -> None:
    offline()
    import torch

    from app.ingestion.ingest import load_embeddings

    torch.set_num_threads(4)
    dev = development()
    capture = read_checkpoint(records / "manifest.json")
    fingerprint = content_fingerprint(capture)
    if any(capture[key] != value for key, value in dev.provenance.items()):
        raise ValueError(
            "Stage B provenance differs from the frozen development package."
        )
    if read_checkpoint(records / "verified-state.json") != capture["production_before"]:
        raise ValueError("Stage B capture has no matching after-state.")

    trials = []
    for query_id in sorted(dev.dataset.queries):
        row = replay_checkpoint(
            records / "queries" / f"{query_id}.json.gz", fingerprint
        )
        for arm, result in row["arms"].items():
            ranking = tuple(point_id for point_id, _ in result["ranking"])
            for budget in (750, 1200):
                trials.append(
                    Trial(
                        query_id,
                        f"{arm}/k{CANDIDATES}-b{budget}",
                        CANDIDATES,
                        ranking,
                        ranking,
                        row["embedding_ms"] + result["search_ms"],
                        budget=budget,
                    )
                )
    embed = load_embeddings(64)
    _, collections, structure, _ = inventory(dev, embed)
    passages = {
        key: passage
        for collection in (*collections.values(), structure.parents)
        for key, passage in collection.items()
    }
    wanted = {point_id for trial in trials for point_id in trial.candidates}
    review = Review(
        dev, {key: passages[key] for key in sorted(wanted)}, embed.token_count
    )
    output = records / "context-budget"
    reference = f"{CONTROL}/k{CANDIDATES}-b750"
    analyze(
        output,
        review,
        trials,
        reference,
        {**dev.provenance, "capture_manifest_sha256": fingerprint},
    )
    rows = read_checkpoint(output / "scores-v1.json.gz")
    checkpoint(output / "matched-comparisons-v1.json", comparisons(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "b-chunking")
    run(parser.parse_args().input)
