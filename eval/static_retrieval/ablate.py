"""Capture controlled native Qdrant ablations for the 50 development questions."""

import argparse
import random
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from time import perf_counter

from app.ingestion.ingest import load_embeddings
from app.models.plan import SearchMode
from eval.ablation import SOURCES, LocalSearch, Treatment, ranks, timed_search
from eval.run_evidence import content_fingerprint, retrieval_runtime
from eval.static_retrieval.common import (
    RESULTS,
    SEED,
    checkpoint,
    client,
    development,
    offline,
    production_state,
    replay_checkpoint,
)

BASELINE = "production-static"


def treatments() -> dict[str, Treatment]:
    arms = {
        f"{name}/{mode.value}/k{k}": Treatment(scope, mode, k)
        for (name, scope), mode, k in product(
            (("all", None), ("asvs", ("asvs",)), ("cheatsheets", ("cheatsheets",))),
            (SearchMode.SIMILARITY, SearchMode.MMR),
            range(3, 9),
        )
    }
    anchor = arms["all/mmr/k5"]
    arms[BASELINE] = Treatment(SOURCES, SearchMode.SIMILARITY, 5)
    for candidates in (10, 40):
        arms[f"mmr/candidates-{candidates}"] = replace(
            anchor, candidate_depth=candidates
        )
    for diversity in (0.25, 0.75):
        arms[f"mmr/diversity-{diversity}"] = replace(anchor, diversity=diversity)
    return arms


def capture_query(
    search: LocalSearch, embed, question: str, arms: dict[str, Treatment], seed: int
) -> dict:
    start = perf_counter()
    if embed.token_count(question) + embed.special_tokens > embed.max_sequence_length:
        raise ValueError("Question exceeds the embedding limit.")
    vector = embed.embed_query(question)
    embedding_ms = (perf_counter() - start) * 1000
    order = list(arms)
    random.Random(seed).shuffle(order)
    rows = {}
    for name in order:
        final, elapsed, failure = timed_search(
            search, vector, arms[name], candidate=False
        )
        rows[name] = {
            "final": ranks(final),
            "retrieval_ms": elapsed,
            "failure": failure,
        }
    probes = {}
    for name in order:
        arm = arms[name]
        for mode in dict.fromkeys((SearchMode.SIMILARITY, arm.mode)):
            scope = "+".join(arm.sources or ())
            diversity = arm.diversity if mode is SearchMode.MMR else 0.5
            key = f"{scope}/{mode.value}/{arm.candidate_depth}/{diversity}"
            if key not in probes:
                treatment = Treatment(
                    arm.sources, mode, 5, arm.candidate_depth, diversity
                )
                hits, elapsed, failure = timed_search(
                    search, vector, treatment, candidate=True
                )
                probes[key] = {
                    "ranking": ranks(hits),
                    "latency_ms": elapsed,
                    "failure": failure,
                }
            rows[name][
                "dense_probe" if mode is SearchMode.SIMILARITY else "mmr_probe"
            ] = key
    return {
        "embedding_ms": embedding_ms,
        "vector_sha256": content_fingerprint(vector),
        "arms": rows,
        "probes": probes,
        "order": order,
    }


def run(output: Path) -> None:
    offline()
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    dev = development()
    arms = treatments()
    qdrant = client()
    try:
        before = production_state(qdrant)
        if before["qdrant"]["sha256"] != dev.provenance["collection_sha256"]:
            raise ValueError("Production Qdrant differs from the frozen snapshot.")
        manifest = {
            "version": 1,
            **dev.provenance,
            "seed": SEED,
            "settings": {name: asdict(treatment) for name, treatment in arms.items()},
            "runtime": retrieval_runtime(),
            "production_before": before,
            "collection": "pretrieve_docs",
            "distance": "cosine",
            "vector_name": "",
            "latency_definition": "One warm final call per query-arm, including response handling. Shared query embedding timed separately; probes excluded.",
            "candidate_definition": "Same-scope dense top-C proxy and separately observed native MMR top-C witness; internal candidates are not exposed.",
        }
        digest = content_fingerprint(manifest)
        checkpoint(output / "manifest.json", manifest)
        order = list(dev.dataset.queries)
        random.Random(SEED).shuffle(order)
        search = LocalSearch(qdrant)
        embed = load_embeddings(32)
        warm = embed.embed_query(dev.dataset.queries[order[0]].question)
        for mode in (SearchMode.SIMILARITY, SearchMode.MMR):
            search(warm, Treatment(None, mode, 5), candidate=False)
        for index, query_id in enumerate(order):
            path = output / "queries" / f"{query_id}.json.gz"
            if path.exists():
                replay_checkpoint(path, digest)
                continue
            row = capture_query(
                search,
                embed,
                dev.dataset.queries[query_id].question,
                arms,
                SEED + index,
            )
            checkpoint(path, {"query_id": query_id, "manifest_sha256": digest, **row})
            print(f"{index + 1}/{len(order)} {query_id}", flush=True)
        after = production_state(qdrant)
        if before != after:
            raise RuntimeError(
                "Production Qdrant or Redis fingerprint changed during capture."
            )
        checkpoint(output / "verified-state.json", after)
    finally:
        qdrant.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "a-dev")
    run(parser.parse_args().output)
