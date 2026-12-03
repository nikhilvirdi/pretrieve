"""Measure the three validated one-search routes in the same local process."""

import argparse
import random
from collections.abc import Callable
from functools import cache
from pathlib import Path
from time import perf_counter_ns

from threadpoolctl import threadpool_limits

from app.ingestion.ingest import load_embeddings
from eval.retrieval_routing.features import extract
from eval.retrieval_routing.opportunities import OUTPUT, STRATEGIES
from eval.retrieval_routing.rules import POLICY, RULES, route
from eval.retrieval_study.freeze_static import frozen_manifest, runtime
from eval.retrieval_study.static_validation import OUTPUT as PRIOR
from eval.run_evidence import content_fingerprint, retrieval_runtime
from eval.static_retrieval.algorithm_experiment import SELECTED_INDEX, selected_index
from eval.static_retrieval.baseline import StaticRetriever, load_config
from eval.static_retrieval.chunk_experiment import CACHE, CONTROL, INDEX_SETTINGS
from eval.static_retrieval.chunking import expanded
from eval.static_retrieval.common import RESULTS as STATIC
from eval.static_retrieval.common import (
    SEED,
    checkpoint,
    development,
    offline,
    read_checkpoint,
    replay_checkpoint,
)
from eval.static_retrieval.index import Ranking, open_index
from eval.static_retrieval.passages import (
    baseline_passages,
    documents,
    fit_context,
    verify_baseline,
)

REPEATS = 3
DECISION_REPEATS = 21


def run(output: Path) -> None:
    offline()
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    dev = development()
    frozen_dir = PRIOR / "c-frozen"
    freeze = frozen_manifest(frozen_dir)
    config = load_config(frozen_dir / "selected.json")
    if (config.candidate_children, config.top_k, config.context_token_cap) != (
        POLICY["work"]["candidates"],
        POLICY["work"]["returned_passages"],
        POLICY["work"]["context_cap"],
    ):
        raise ValueError("Frozen comparator does not match the declared work budget.")
    prior = read_checkpoint(PRIOR / "d-oracle" / "per-query.json.gz")
    features_path = output / "b-features"
    features = read_checkpoint(features_path / "per-query.json.gz")
    feature_manifest = read_checkpoint(features_path / "manifest.json")
    if feature_manifest["freeze_sha256"] != content_fingerprint(freeze):
        raise ValueError("Feature benchmark used a different frozen comparator.")
    directory = output / "c-rules"
    checkpoint(directory / "policy.json", POLICY)
    setup = perf_counter_ns()
    embed = load_embeddings(64)
    structure, dense, dense_metadata = selected_index(
        dev, embed, CACHE / SELECTED_INDEX
    )
    tokenizer = cache(embed.token_count)
    sources = list(documents())
    original = baseline_passages(sources, tokenizer)
    verify_baseline(original, dev, sources)
    original_path = CACHE / CONTROL
    if not (original_path / "manifest.json").exists():
        raise ValueError("The verified original isolated index is required.")
    provenance = {
        **dev.provenance,
        "normalized_float32": True,
        "batch_size": 64,
        "engine": "numpy exact cosine",
        **INDEX_SETTINGS[CONTROL],
    }
    original_index, original_metadata = open_index(
        original_path, original, embed, {}, provenance
    )
    for name, metadata in (
        (CONTROL, original_metadata),
        (SELECTED_INDEX, dense_metadata),
    ):
        if (
            metadata["vectors_sha256"]
            != read_checkpoint(STATIC / "b-chunking" / "indexes" / f"{name}.json")[
                "vectors_sha256"
            ]
        ):
            raise ValueError(f"{name} vectors differ from the validated index.")
    retriever = StaticRetriever(config, structure, tokenizer)
    if feature_manifest["idf_sha256"] != content_fingerprint(retriever.index.idf):
        raise ValueError("Feature IDF differs from the validated corpus vocabulary.")
    counts = retriever.tokens | {
        key: tokenizer(passage.text) for key, passage in original.items()
    }
    passages = structure.parents | original
    setup_ms = (perf_counter_ns() - setup) / 1_000_000
    manifest = {
        **dev.provenance,
        "freeze_sha256": content_fingerprint(freeze),
        "judgment_snapshot_sha256": freeze["judgment_snapshot_sha256"],
        "policy_sha256": content_fingerprint(POLICY),
        "feature_manifest_sha256": content_fingerprint(feature_manifest),
        "oracle_sha256": content_fingerprint(prior),
        "seed": SEED,
        "repeats": REPEATS,
        "decision_repeats": DECISION_REPEATS,
        "runtime": retrieval_runtime() | runtime(),
        "index_hashes": {
            CONTROL: original_metadata["vectors_sha256"],
            SELECTED_INDEX: dense_metadata["vectors_sha256"],
        },
        "timing": "One warmed local process. Retrieval includes query encoding when needed, ranking, parent mapping, token budgeting and passage access. Transport, response construction and index startup are excluded. Rule measurements include feature extraction and recipe execution.",
    }
    fingerprint = content_fingerprint(manifest)
    checkpoint(directory / "manifest.json", manifest)
    if not (directory / "overhead.json").exists():
        checkpoint(
            directory / "overhead.json",
            {
                "setup_ms": setup_ms,
                "additional_dense_vector_bytes": {
                    CONTROL: original_metadata["vector_bytes"],
                    SELECTED_INDEX: dense_metadata["vector_bytes"],
                },
                "additional_embedding_weights": "One pinned MiniLM checkpoint for both dense strategies. Frozen BM25 runtime does not require the embedding weights.",
                "uses_existing_corpus_idf_for_features": True,
            },
        )

    def dense_rank(question: str, search: Callable) -> Ranking:
        if (
            embed.token_count(question) + embed.special_tokens
            > embed.max_sequence_length
        ):
            raise ValueError("Query exceeds the pinned embedding limit.")
        return search(embed.embed_query(question), config.candidate_children)

    def retrieve(strategy: str, question: str) -> dict:
        started = perf_counter_ns()
        if strategy == "bm25":
            children = retriever.index.search(question, depth=config.candidate_children)
        elif strategy == "dense":
            children = dense_rank(question, dense.search)
        else:
            children = dense_rank(question, original_index.search)
        ranking = (
            expanded(children, structure.parent_by_child)
            if strategy != "original"
            else children
        )
        final = fit_context(
            (key for key, _ in ranking),
            counts.__getitem__,
            config.top_k,
            config.context_token_cap,
        )
        context = [passages[key].text for key in final]
        elapsed = perf_counter_ns() - started
        return {
            "child_ranking": children,
            "ranking": ranking,
            "final": final,
            "candidate_count": len(children),
            "actual_tokens": sum(counts[key] for key in final),
            "characters": sum(map(len, context)),
            "ns": elapsed,
        }

    qids = sorted(dev.dataset.queries)
    if len(qids) != 50 or set(qids) != set(prior) or set(qids) != set(features):
        raise ValueError("Incomplete frozen query inventory.")
    with threadpool_limits(limits=1, user_api="blas"):
        for strategy in STRATEGIES:
            retrieve(strategy, dev.dataset.queries[qids[0]].question)
        for repetition in range(REPEATS):
            order = list(qids)
            rng = random.Random(SEED + repetition)
            rng.shuffle(order)
            for position, qid in enumerate(order):
                target = directory / "search" / f"{repetition}-{qid}.json.gz"
                if target.exists():
                    replay_checkpoint(target, fingerprint)
                    continue
                question = dev.dataset.queries[qid].question
                strategies = list(STRATEGIES)
                random.Random(SEED + repetition * len(qids) + position).shuffle(
                    strategies
                )
                results = {name: retrieve(name, question) for name in strategies}
                for name, result in results.items():
                    expected = next(
                        row for row in prior[qid]["catalog"] if row["arm"] == name
                    )
                    if (
                        result["final"] != expected["scored_final"]
                        or [key for key, _ in result["ranking"]]
                        != expected["unbudgeted_order"]
                    ):
                        raise ValueError(f"Archived rank differs for {qid}/{name}.")
                expected_static = replay_checkpoint(
                    frozen_dir / "queries" / f"{qid}.json.gz",
                    content_fingerprint(freeze),
                )
                if [
                    list(hit) for hit in results["bm25"]["child_ranking"]
                ] != expected_static["child_ranking"]:
                    raise ValueError("Frozen BM25 child order or scores changed.")
                checkpoint(
                    target,
                    {
                        "manifest_sha256": fingerprint,
                        "query": qid,
                        "order": strategies,
                        "strategies": results,
                    },
                )

    for qid in qids:
        target = directory / "decisions" / f"{qid}.json.gz"
        if target.exists():
            replay_checkpoint(target, fingerprint)
            continue
        question = dev.dataset.queries[qid].question
        prepared = extract(question, retriever.index.idf)
        if content_fingerprint(prepared.__dict__) != content_fingerprint(
            features[qid]["features"]
        ):
            raise ValueError(
                "Query feature reproduction differs from the stage B capture."
            )
        outcome = {}
        for rule in RULES:
            latencies = []
            rule_only = []
            decisions = set()
            for _ in range(DECISION_REPEATS):
                start = perf_counter_ns()
                if rule == "default":
                    chosen = "bm25"
                else:
                    chosen = route(rule, extract(question, retriever.index.idf))
                latencies.append(perf_counter_ns() - start)
                decisions.add(chosen)
                start = perf_counter_ns()
                route(rule, prepared)
                rule_only.append(perf_counter_ns() - start)
            if len(decisions) != 1:
                raise ValueError("Route choice varied across repetitions.")
            outcome[rule] = {
                "strategy": decisions.pop(),
                "ns": latencies,
                "rule_only_ns": rule_only,
            }
        checkpoint(
            target, {"manifest_sha256": fingerprint, "query": qid, "rules": outcome}
        )
    checkpoint(
        directory / "parity.json",
        {
            "queries": qids,
            "strategies": STRATEGIES,
            "repeats": REPEATS,
            "exact_order_checks": len(qids) * len(STRATEGIES) * REPEATS,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    run(parser.parse_args().output)
