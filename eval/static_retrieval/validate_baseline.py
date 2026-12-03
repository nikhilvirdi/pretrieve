"""Recompare the finalists on one judgment snapshot and verify the selected entry point."""

import argparse
import random
import tracemalloc
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from eval.run_evidence import content_fingerprint, load_input
from eval.static_retrieval import algorithm_experiment, chunk_experiment
from eval.static_retrieval.ablate import BASELINE
from eval.static_retrieval.baseline import (
    CONFIG,
    StaticRetriever,
    load_config,
    open_tokenizer,
)
from eval.static_retrieval.common import (
    RESULTS,
    SEED,
    checkpoint,
    client,
    development,
    offline,
    production_state,
    read_checkpoint,
    replay_checkpoint,
)
from eval.static_retrieval.passages import baseline_passages, documents, verify_baseline
from eval.static_retrieval.score import Review, analyze
from eval.static_retrieval.score_ablation import capture_trials

SELECTED = "bm25/k8-b1200"
CONTENDERS = {
    "dense/k8-b750",
    "dense/k8-b1200",
    "bm25/k8-b750",
    SELECTED,
    "hybrid/k8-b750",
    "hybrid/k8-b1200",
    "rrf/k8-b1200",
    "rrf-pool10/k8-b1200",
    "rrf-pool40/k8-b1200",
    "dense-rerank20/k8-b1200",
    "bm25-rerank20/k8-b1200",
    "rrf-rerank20/k8-b1200",
}


def reviewed_negatives(stage_c: Path) -> tuple[dict[tuple[str, str], str], str]:
    audit, audit_hash = load_input(stage_c / "rank-blind-review-v1.json")
    queue = stage_c / "final-review-queue-v1.json.gz"
    from hashlib import sha256

    if sha256(queue.read_bytes()).hexdigest() != audit["source_queue_sha256"]:
        raise ValueError("Rank-blind source queue differs from the reviewed content.")
    expected = []
    seen_questions = set()
    for row in read_checkpoint(queue):
        qid = row["query_id"]
        if qid in seen_questions or len(row["text"]) > 780:
            continue
        expected.append((qid, row["point_id"]))
        seen_questions.add(qid)
        if len(expected) == 10:
            break
    decisions = audit["decisions"]
    if [(row["query"], row["id"]) for row in decisions] != expected or any(
        row["label"] != "irrelevant" or not row["reason"].strip() for row in decisions
    ):
        raise ValueError("Spot review does not match the declared rank-blind sample.")
    return {
        (row["query"], row["id"]): f"Model semantic spot review: {row['reason']}"
        for row in decisions
    }, audit_hash


def capture_baseline(
    retriever: StaticRetriever, query: str, expected: dict, final: list[str]
) -> dict:
    start = perf_counter()
    result = retriever.retrieve(query)
    latency = (perf_counter() - start) * 1000
    actual = [document.metadata["chunk_id"] for document in result.documents]
    if (
        actual != final
        or [list(hit) for hit in result.child_ranking] != expected["candidate_children"]
    ):
        raise ValueError(
            "The packaged baseline differs from the measured final or candidate order."
        )
    if [list(hit) for hit in result.parent_ranking] != expected["ordered_parents"]:
        raise ValueError("Parent expansion differs from the algorithm experiment.")
    if (
        len(actual) > retriever.config.top_k
        or sum(doc.metadata["context_tokens"] for doc in result.documents)
        > retriever.config.context_token_cap
    ):
        raise ValueError("The selected entry point violated its context limits.")
    return {
        "final_ids": actual,
        "child_ranking": result.child_ranking,
        "parent_ranking": result.parent_ranking,
        "latency_ms": latency,
        "context_tokens": sum(
            doc.metadata["context_tokens"] for doc in result.documents
        ),
    }


def run(output: Path) -> None:
    offline()
    dev = development()
    stage_a, stage_b, stage_c = (
        RESULTS / name for name in ("a-dev", "b-chunking", "c-algorithms")
    )
    if not (stage_c / "targeted-comparisons-v1.json").exists():
        raise ValueError("Stage C must be complete before final verification.")
    c_manifest = read_checkpoint(stage_c / "manifest.json")
    b_manifest = read_checkpoint(stage_b / "manifest.json")
    audited, audit_hash = reviewed_negatives(stage_c)
    c_final = {
        row["query"]: row["scored_final"]
        for row in read_checkpoint(stage_c / "scores-v1.json.gz")
        if row["arm"] == SELECTED
    }
    a_trials, a_manifest = capture_trials(stage_a, set(dev.dataset.queries))
    fingerprints = {
        name: content_fingerprint(manifest)
        for name, manifest in (("a", a_manifest), ("b", b_manifest), ("c", c_manifest))
    }
    for manifest in (a_manifest, b_manifest, c_manifest):
        if any(manifest[key] != value for key, value in dev.provenance.items()):
            raise ValueError(
                "A contender was captured against a different development snapshot."
            )
    qdrant = client()
    try:
        before = production_state(qdrant)
        if any(
            before != read_checkpoint(stage / "verified-state.json")
            for stage in (stage_a, stage_b, stage_c)
        ):
            raise ValueError("Production state differs from the earlier stages.")
        config, config_hash = load_input(CONFIG)
        manifest = {
            "version": 1,
            **dev.provenance,
            "production_before": before,
            "source_captures_sha256": fingerprints,
            "rank_blind_audit_sha256": audit_hash,
            "selected": SELECTED,
            "selected_config": config,
            "selected_config_sha256": config_hash,
            "warm_latency_note": "Selected latency includes context count lookups and Document assembly. Other arm timings are reused verbatim with the source stage's transport and boundaries.",
        }
        fingerprint = content_fingerprint(manifest)
        checkpoint(output / "manifest.json", manifest)
        expected_config = load_config()
        if not (output / "runtime-overhead.json").exists():
            tracemalloc.start()
            started = perf_counter()
            try:
                retriever = StaticRetriever.open()
                live, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            checkpoint(
                output / "runtime-overhead.json",
                {
                    "setup_ms_with_memory_tracing": (perf_counter() - started) * 1000,
                    "python_allocated_bytes": live,
                    "python_peak_build_bytes": peak,
                    "parents": len(retriever.parents),
                    "lexical_children": len(retriever.index.counts),
                    "includes_vector_weights": False,
                },
            )
        else:
            retriever = StaticRetriever.open()
        if retriever.config != expected_config:
            raise ValueError(
                "The verified static runtime loaded a different configuration."
            )
        trials = [
            replace(
                trial,
                arm="original-static/k5"
                if trial.arm == BASELINE
                else "original-dense/k8",
            )
            for trial in a_trials
            if trial.arm in (BASELINE, "all/similarity/k8")
        ]
        order = list(dev.dataset.queries)
        random.Random(SEED).shuffle(order)
        for position, qid in enumerate(order):
            question = dev.dataset.queries[qid].question
            b_row = replay_checkpoint(
                stage_b / "queries" / f"{qid}.json.gz", fingerprints["b"]
            )
            trials.extend(
                trial
                for trial in chunk_experiment.trials_from_capture(b_row)
                if trial.arm
                in (
                    "recursive-250-50/k5",
                    "recursive-250-50/k8-b750",
                    "recursive-250-50/k8-b1200",
                )
            )
            c_row = replay_checkpoint(
                stage_c / "queries" / f"{qid}.json.gz", fingerprints["c"]
            )
            path = output / "queries" / f"{qid}.json.gz"
            if path.exists():
                captured = replay_checkpoint(path, fingerprint)
            else:
                captured = {
                    "query_id": qid,
                    "manifest_sha256": fingerprint,
                    **capture_baseline(
                        retriever, question, c_row["arms"]["bm25"], c_final[qid]
                    ),
                }
                checkpoint(path, captured)
                print(f"{position + 1}/{len(order)} verified {qid}", flush=True)
            trials.extend(
                replace(trial, latency_ms=captured["latency_ms"])
                if trial.arm == SELECTED
                else trial
                for trial in algorithm_experiment.trials_from_capture(c_row)
                if trial.arm in CONTENDERS
            )
        count = open_tokenizer(expected_config)
        sources = list(documents())
        baseline = baseline_passages(sources, count)
        verify_baseline(baseline, dev, sources)
        passages = {**baseline, **retriever.parents}
        wanted = {
            point_id for trial in trials for point_id in trial.final + trial.candidates
        }
        review = Review(dev, {key: passages[key] for key in sorted(wanted)}, count)
        after = production_state(qdrant)
        if before != after:
            raise ValueError(
                "Production Qdrant or Redis changed during final verification."
            )
        checkpoint(output / "verified-state.json", after)
        analyze(
            output,
            review,
            trials,
            "original-static/k5",
            {
                **dev.provenance,
                "capture_manifest_sha256": fingerprint,
                "model_semantic_spot_review_sha256": audit_hash,
            },
            audited_negatives=audited,
        )
    finally:
        qdrant.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "d-static")
    run(parser.parse_args().output)
