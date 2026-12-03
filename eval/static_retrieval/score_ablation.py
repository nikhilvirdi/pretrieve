"""Score the captured Stage A trials using a shared rank-blind judgment snapshot."""

import argparse
from functools import cache
from pathlib import Path

from app.ingestion.ingest import load_embeddings
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.ablate import BASELINE
from eval.static_retrieval.common import (
    RESULTS,
    development,
    offline,
    read_checkpoint,
    replay_checkpoint,
)
from eval.static_retrieval.passages import baseline_passages, documents, verify_baseline
from eval.static_retrieval.score import Review, Trial, analyze


def ids(ranking: list[dict] | None) -> tuple[str, ...]:
    return tuple(hit["id"] for hit in ranking or ())


def capture_trials(directory: Path, dev_ids: set[str]) -> tuple[list[Trial], dict]:
    manifest = read_checkpoint(directory / "manifest.json")
    fingerprint = content_fingerprint(manifest)
    if (
        read_checkpoint(directory / "verified-state.json")
        != manifest["production_before"]
    ):
        raise ValueError("Capture has no matching after-state.")
    trials = []
    for query_id in sorted(dev_ids):
        capture = replay_checkpoint(
            directory / "queries" / f"{query_id}.json.gz", fingerprint
        )
        if (
            capture["query_id"] != query_id
            or capture["arms"].keys() != manifest["settings"].keys()
        ):
            raise ValueError("Capture does not match its query/arm inventory.")
        for name, row in capture["arms"].items():
            settings = manifest["settings"][name]
            final = ids(row["final"])
            dense = capture["probes"][row["dense_probe"]]
            candidates = ids(dense["ranking"])
            witness = (
                capture["probes"][row["mmr_probe"]] if "mmr_probe" in row else dense
            )
            full = ids(witness["ranking"])
            compatible = (
                not (dense["failure"] or witness["failure"])
                and set(final) <= set(candidates)
                and (
                    "mmr_probe" not in row
                    or (final == full[: len(final)] and set(full) == set(candidates))
                )
            )
            trials.append(
                Trial(
                    query_id,
                    name,
                    settings["depth"],
                    final,
                    candidates,
                    row["retrieval_ms"] + capture["embedding_ms"],
                    tuple(settings["sources"]) if settings["sources"] else None,
                    compatible,
                    row["failure"],
                )
            )
    return trials, manifest


def run(directory: Path) -> None:
    offline()
    import torch

    torch.set_num_threads(4)
    dev = development()
    trials, settings = capture_trials(directory, set(dev.dataset.queries))
    if any(settings[key] != value for key, value in dev.provenance.items()):
        raise ValueError("Capture dataset or model differs from the frozen inputs.")
    embed = load_embeddings(32)
    sources = list(documents())
    count = cache(embed.token_count)
    passages = baseline_passages(sources, count)
    verify_baseline(passages, dev, sources)
    if len(passages) != settings["production_before"]["qdrant"]["points"]:
        raise ValueError("Recreated corpus has a different point count.")
    wanted = {
        point_id for trial in trials for point_id in trial.final + trial.candidates
    }
    review = Review(
        dev,
        {point_id: passages[point_id] for point_id in sorted(wanted)},
        count,
    )
    analyze(
        directory,
        review,
        trials,
        BASELINE,
        {**dev.provenance, "capture_manifest_sha256": content_fingerprint(settings)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "a-dev")
    run(parser.parse_args().input)
