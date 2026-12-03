"""Capture static retrieval methods on the selected development chunk representation."""

import argparse
import random
import tracemalloc
from dataclasses import asdict, replace
from functools import cache
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from app.ingestion.ingest import CorpusEmbeddings, load_embeddings
from eval.candidate_pool import BM25
from eval.run_evidence import content_fingerprint, retrieval_runtime
from eval.static_retrieval.algorithms import (
    Method,
    Reranker,
    lexical_index,
    read_reranker,
    retrieve_children,
)
from eval.static_retrieval.chunk_experiment import (
    CACHE,
    INDEX_SETTINGS,
    LIMITS,
    PARENT,
    expanded,
)
from eval.static_retrieval.chunking import Structured, structured_passages
from eval.static_retrieval.common import (
    RESULTS,
    SEED,
    Development,
    checkpoint,
    client,
    development,
    offline,
    production_state,
    read_checkpoint,
    replay_checkpoint,
)
from eval.static_retrieval.index import DenseIndex, open_index
from eval.static_retrieval.passages import documents
from eval.static_retrieval.score import PRIMARY, Review, Trial, analyze, paired

SELECTED_INDEX = "enriched"


def methods(include_reranker: bool) -> dict[str, Method]:
    lexical = Method("bm25", identifiers=True)
    rrf = Method("rrf", identifiers=True)
    dense = Method("dense")
    result = {
        "dense": dense,
        "bm25": Method("bm25"),
        "bm25-identifiers": lexical,
        "hybrid": Method("hybrid", identifiers=True),
        "rrf": rrf,
        "rrf-legacy-tokens": replace(rrf, identifiers=False),
        "rrf-constant20": replace(rrf, rrf_constant=20),
        "rrf-pool10": replace(rrf, pool=10),
        "rrf-pool40": replace(rrf, pool=40),
    }
    if include_reranker:
        result.update(
            {
                "dense-rerank10": replace(dense, rerank=10),
                "dense-rerank20": replace(dense, rerank=20),
                "bm25-rerank20": replace(lexical, rerank=20),
                "rrf-rerank20": replace(rrf, rerank=20),
            }
        )
    return result


def selected_index(
    dev: Development, embed: CorpusEmbeddings, path: Path
) -> tuple[Structured, DenseIndex, dict]:
    structure = structured_passages(
        list(documents()),
        cache(embed.token_count),
        target=180,
        maximum=embed.max_sequence_length - embed.special_tokens,
        parent_target=450,
    )
    provenance = {
        **dev.provenance,
        "normalized_float32": True,
        "batch_size": 64,
        "engine": "numpy exact cosine",
    }
    if not (path / "manifest.json").exists():
        raise ValueError("Rebuild the verified Stage B index before using Stage C.")
    dense, metadata = open_index(
        path,
        structure.enriched,
        embed,
        {},
        {**provenance, **INDEX_SETTINGS[SELECTED_INDEX]},
    )
    return structure, dense, metadata


def lexical_indexes(structure: Structured) -> tuple[dict[bool, BM25], dict]:
    result, overhead = {}, {}
    for identifiers in (False, True):
        tracemalloc.start()
        started = perf_counter()
        try:
            index = lexical_index(structure.enriched, identifiers=identifiers)
            current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        result[identifiers] = index
        overhead[str(identifiers)] = {
            "documents": len(index.counts),
            "vocabulary": len(index.idf),
            "nonzero_document_term_pairs": sum(
                len(counts) for counts in index.counts.values()
            ),
            "build_ms_with_memory_tracing": (perf_counter() - started) * 1000,
            "python_allocated_bytes": current,
            "python_peak_build_bytes": peak,
        }
    return result, overhead


def capture_method(
    method: Method,
    query: str,
    vector: list[float],
    embedding_ms: float,
    dense: DenseIndex,
    lexical: BM25 | None,
    structure: Structured,
    reranker: Reranker | None,
) -> dict:
    started = perf_counter()
    ranks = retrieve_children(method, query, vector, dense, lexical)
    candidate_ms = (perf_counter() - started) * 1000
    candidates = (
        ranks["combined"][: method.rerank] if method.rerank else ranks["combined"]
    )
    rerank_ms = 0.0
    ranking = candidates
    if method.rerank:
        if reranker is None:
            raise ValueError("A configured reranking arm has no local reranker.")
        started = perf_counter()
        ranking = reranker.rank(
            query, [(key, structure.enriched[key].text) for key, _ in candidates]
        )
        rerank_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    final = expanded(ranking, structure.parent_by_child)
    expansion_ms = (perf_counter() - started) * 1000
    return {
        "dense": ranks["dense"],
        "lexical": ranks["lexical"],
        "combined": ranks["combined"],
        "candidate_children": candidates,
        "ordered_children": ranking,
        "candidate_parents": expanded(candidates, structure.parent_by_child),
        "ordered_parents": final,
        "candidate_ms": candidate_ms,
        "rerank_ms": rerank_ms,
        "expansion_ms": expansion_ms,
        "latency_ms": candidate_ms
        + rerank_ms
        + expansion_ms
        + (embedding_ms if method.dense else 0),
    }


def capture_query(
    question: str,
    embed: CorpusEmbeddings,
    arms: dict[str, Method],
    dense: DenseIndex,
    lexical: dict[bool, BM25],
    structure: Structured,
    reranker: Reranker | None,
    seed: int,
) -> dict:
    started = perf_counter()
    if embed.token_count(question) + embed.special_tokens > embed.max_sequence_length:
        raise ValueError("Question exceeds the query encoder limit.")
    vector = embed.embed_query(question)
    embedding_ms = (perf_counter() - started) * 1000
    order = list(arms)
    random.Random(seed).shuffle(order)
    return {
        "execution_order": order,
        "embedding_ms": embedding_ms,
        "vector_sha256": content_fingerprint(vector),
        "arms": {
            name: capture_method(
                arms[name],
                question,
                vector,
                embedding_ms,
                dense,
                lexical[arms[name].identifiers] if arms[name].lexical else None,
                structure,
                reranker,
            )
            for name in order
        },
    }


def trials_from_capture(row: dict) -> list[Trial]:
    trials = []
    for arm, rank in row["arms"].items():
        final = tuple(key for key, _ in rank["ordered_parents"])
        candidates = tuple(key for key, _ in rank["candidate_parents"])
        for k, budget in LIMITS:
            suffix = f"k{k}" + (f"-b{budget}" if budget else "")
            trials.append(
                Trial(
                    row["query_id"],
                    f"{arm}/{suffix}",
                    k,
                    final[:k],
                    candidates,
                    rank["latency_ms"],
                    budget=budget,
                )
            )
    return trials


def targeted_comparisons(output: Path) -> None:
    rows = read_checkpoint(output / "scores-v1.json.gz")
    indexed = {(row["arm"], row["query"]): row for row in rows}
    references = {
        "bm25-identifiers": "bm25",
        "rrf": "rrf-legacy-tokens",
        "rrf-constant20": "rrf",
        "rrf-pool10": "rrf",
        "rrf-pool40": "rrf",
        "dense-rerank10": "dense",
        "dense-rerank20": "dense-rerank10",
        "bm25-rerank20": "bm25-identifiers",
        "rrf-rerank20": "rrf",
    }
    result = {}
    for arm in sorted({row["arm"] for row in rows}):
        name, cutoff = arm.split("/")
        if name not in references:
            continue
        reference = f"{references[name]}/{cutoff}"
        delta = {metric: {} for metric in PRIMARY}
        for (label, qid), row in indexed.items():
            if label != arm:
                continue
            previous = indexed[reference, qid]
            for metric in PRIMARY:
                left, right = row["metrics"][metric], previous["metrics"][metric]
                if left is not None and right is not None:
                    delta[metric][qid] = left - right
        result[arm] = {
            "reference": reference,
            "per_query": delta,
            "paired": {
                metric: paired(list(values.values()))
                for metric, values in delta.items()
            },
        }
    checkpoint(output / "targeted-comparisons-v1.json", result)


def run(output: Path, cache: Path, skip_reranker: bool) -> None:
    offline()
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    dev = development()
    previous = RESULTS / "b-chunking"
    if not (previous / "context-budget" / "matched-comparisons-v1.json").exists():
        raise ValueError("Complete the Stage B comparisons before Stage C.")
    qdrant = client()
    try:
        before = production_state(qdrant)
        if before != read_checkpoint(previous / "verified-state.json"):
            raise ValueError("Production state differs from verified Stage B.")
        embed = load_embeddings(64)
        structure, dense, dense_metadata = selected_index(
            dev, embed, cache / SELECTED_INDEX
        )
        if (
            dense_metadata["vectors_sha256"]
            != read_checkpoint(previous / "indexes" / "enriched.json")["vectors_sha256"]
        ):
            raise ValueError("Selected dense index differs from verified Stage B.")
        reranker, model = read_reranker() if not skip_reranker else (None, None)
        arms = methods(reranker is not None)
        manifest = {
            "version": 1,
            **dev.provenance,
            "production_before": before,
            "stage_b_capture_sha256": content_fingerprint(
                read_checkpoint(previous / "manifest.json")
            ),
            "index": SELECTED_INDEX,
            "return": PARENT,
            "index_sha256": dense_metadata["vectors_sha256"],
            "methods": {name: asdict(arm) for name, arm in arms.items()},
            "limits": LIMITS,
            "seed": SEED,
            "reranker_model": model,
            "runtime": retrieval_runtime()
            | {
                name: version(name)
                for name in ("numpy", "threadpoolctl", "huggingface-hub", "safetensors")
            },
            "latency_definition": "Query encoding where applicable, actual candidate searches and fusion, reranking, and parent ID expansion. Context scoring and diagnostic pools excluded.",
        }
        fingerprint = content_fingerprint(manifest)
        checkpoint(output / "manifest.json", manifest)
        lexical, overhead = lexical_indexes(structure)
        if not (output / "lexical-overhead.json").exists():
            checkpoint(output / "lexical-overhead.json", overhead)
        order = list(dev.dataset.queries)
        random.Random(SEED).shuffle(order)
        trials = []
        parity = {}
        with threadpool_limits(limits=1, user_api="blas"):
            capture_query(
                dev.dataset.queries[order[0]].question,
                embed,
                arms,
                dense,
                lexical,
                structure,
                reranker,
                SEED,
            )
            for position, qid in enumerate(order):
                path = output / "queries" / f"{qid}.json.gz"
                if path.exists():
                    row = replay_checkpoint(path, fingerprint)
                else:
                    row = {
                        "query_id": qid,
                        "manifest_sha256": fingerprint,
                        **capture_query(
                            dev.dataset.queries[qid].question,
                            embed,
                            arms,
                            dense,
                            lexical,
                            structure,
                            reranker,
                            SEED + position,
                        ),
                    }
                    checkpoint(path, row)
                    print(f"{position + 1}/{len(order)} {qid}", flush=True)
                stage_b = read_checkpoint(previous / "queries" / path.name)
                parity[qid] = [
                    key for key, _ in row["arms"]["dense"]["ordered_parents"]
                ] == [key for key, _ in stage_b["arms"][PARENT]["ranking"]]
                trials.extend(trials_from_capture(row))
        if not all(parity.values()):
            raise ValueError("Dense control ranks changed between Stage B and Stage C.")
        checkpoint(output / "dense-control-parity.json", parity)
        after = production_state(qdrant)
        if before != after:
            raise ValueError("Production Qdrant or Redis changed during Stage C.")
        checkpoint(output / "verified-state.json", after)
        print(
            f"Captured {len(trials)} comparisons; verifying the pooled candidates.",
            flush=True,
        )
        wanted = {
            point_id for trial in trials for point_id in trial.final + trial.candidates
        }
        review = Review(
            dev,
            {key: structure.parents[key] for key in sorted(wanted)},
            embed.token_count,
        )
        references = {trial.arm: f"dense/{trial.arm.split('/')[1]}" for trial in trials}
        analyze(
            output,
            review,
            trials,
            references,
            {**dev.provenance, "capture_manifest_sha256": fingerprint},
        )
        targeted_comparisons(output)
    finally:
        qdrant.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "c-algorithms")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--skip-reranker", action="store_true")
    args = parser.parse_args()
    run(args.output, args.cache, args.skip_reranker)
