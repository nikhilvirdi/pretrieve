"""Compare isolated chunk collections at equal depth and equal context budgets."""

import argparse
import random
from collections import defaultdict
from collections.abc import Callable
from functools import cache
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from app.ingestion.ingest import CorpusEmbeddings, load_embeddings
from eval.evidence_mapping import digest
from eval.evidence_metrics import add_interval
from eval.run_evidence import content_fingerprint, retrieval_runtime
from eval.static_retrieval.chunking import expanded, structured_passages
from eval.static_retrieval.common import (
    RESULTS,
    ROOT,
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
from eval.static_retrieval.index import (
    DenseIndex,
    Matrix,
    checked_embeddings,
    open_index,
    production_vectors,
)
from eval.static_retrieval.passages import (
    Passage,
    baseline_passages,
    documents,
    map_passages,
    verify_baseline,
)
from eval.static_retrieval.score import Review, Trial, analyze

CACHE = ROOT.parent / ".cache" / "static-retrieval"
CONTROL = "recursive-250-50"
PARENT = "enriched-parent"
INDEX_SETTINGS = {
    CONTROL: {
        "method": "production recursive section split",
        "target": 250,
        "overlap": 50,
    },
    "recursive-180-50": {
        "method": "recursive section split",
        "target": 180,
        "overlap": 50,
    },
    "recursive-180-25": {
        "method": "recursive section split",
        "target": 180,
        "overlap": 25,
    },
    "structured": {
        "method": "ASVS rows and Markdown structural boundaries",
        "pack_target": 180,
        "maximum": 254,
    },
    "enriched": {
        "method": "structured with source headings and ASVS table labels",
        "pack_target": 180,
        "maximum": 254,
    },
}
LIMITS = ((5, None), (8, None), (8, 750), (8, 1200))
CANDIDATES = 20


def source_audit(
    passages: dict[str, Passage],
    dev: Development,
    texts: dict,
    count: Callable[[str], int],
) -> dict:
    covered: dict[str, list] = defaultdict(list)
    whole = set()
    units = dev.dataset.clause_units()
    body_chars = 0
    per_document: dict[tuple[str, str], list] = defaultdict(list)
    for passage in passages.values():
        key = passage.document.source, passage.document.path
        corpus_text = texts[key]
        span = passage.span
        if (
            span.end > len(corpus_text)
            or corpus_text[span.start : span.end] != passage.body
            or digest(passage.body) != span.sha256
            or dev.dataset.sources[key[0]] != passage.document.revision
        ):
            raise ValueError(f"Source alignment error for {passage.id}.")
        body_chars += len(passage.body)
        add_interval(per_document[key], span.start, span.end)
    for mapping in map_passages(passages, dev).values():
        for fragment in mapping.fragments:
            anchor = units[fragment.clause].clauses[fragment.clause]
            if (fragment.start, fragment.end) == (anchor.start, anchor.end):
                whole.add(fragment.clause)
            add_interval(covered[fragment.clause], fragment.start, fragment.end)
    required = {
        clause
        for query in dev.dataset.queries.values()
        for group in query.groups.values()
        if group.role == "required"
        for option in group.alternatives
        for clause in option.content | option.conditions
    }
    missing = sorted(
        clause
        for clause in required
        if covered[clause]
        != [(units[clause].clauses[clause].start, units[clause].clauses[clause].end)]
    )
    union_chars = sum(
        right - left for intervals in per_document.values() for left, right in intervals
    )
    return {
        "source_aligned": len(passages),
        "source_characters": body_chars,
        "repeated_source_characters": body_chars - union_chars,
        "required_clauses": len(required),
        "required_clauses_whole_in_one_passage": len(whole & required),
        "required_clauses_missing_any_character": missing,
        "max_returned_tokens": max(count(p.text) for p in passages.values()),
    }


def inventory(dev: Development, embed: CorpusEmbeddings):
    started = perf_counter()
    sources = list(documents())
    count = cache(embed.token_count)
    baseline = baseline_passages(sources, count)
    verify_baseline(baseline, dev, sources)
    timings = {CONTROL: (perf_counter() - started) * 1000}
    collections = {CONTROL: baseline}
    for name, overlap in (("recursive-180-50", 50), ("recursive-180-25", 25)):
        started = perf_counter()
        collections[name] = baseline_passages(sources, count, size=180, overlap=overlap)
        timings[name] = (perf_counter() - started) * 1000
    started = perf_counter()
    structure = structured_passages(
        sources,
        count,
        target=180,
        maximum=embed.max_sequence_length - embed.special_tokens,
        parent_target=450,
    )
    timings["structured_and_enriched"] = (perf_counter() - started) * 1000
    collections.update(structured=structure.plain, enriched=structure.enriched)
    return sources, collections, structure, timings


def capture(
    query: str,
    embed: CorpusEmbeddings,
    indexes: dict[str, DenseIndex],
    parent_by_child: dict[str, str],
    seed: int,
) -> dict:
    started = perf_counter()
    if embed.token_count(query) + embed.special_tokens > embed.max_sequence_length:
        raise ValueError("Question exceeds the query encoder limit.")
    vector = embed.embed_query(query)
    embedding_ms = (perf_counter() - started) * 1000
    names = list(indexes)
    random.Random(seed).shuffle(names)
    arms = {}
    for name in names:
        started = perf_counter()
        ranking = indexes[name].search(vector, CANDIDATES)
        elapsed = (perf_counter() - started) * 1000
        arms[name] = {"ranking": ranking, "search_ms": elapsed}
        if name == "enriched":
            started = perf_counter()
            parent_ranks = expanded(ranking, parent_by_child)
            arms[PARENT] = {
                "ranking": parent_ranks,
                "search_ms": elapsed + (perf_counter() - started) * 1000,
                "child_ranking": ranking,
            }
    return {
        "embedding_ms": embedding_ms,
        "vector_sha256": content_fingerprint(vector),
        "arms": arms,
    }


def trials_from_capture(row: dict) -> list[Trial]:
    trials = []
    for arm, result in row["arms"].items():
        ranking = tuple(point_id for point_id, _ in result["ranking"])
        for k, budget in LIMITS:
            suffix = f"k{k}" + (f"-b{budget}" if budget else "")
            trials.append(
                Trial(
                    row["query_id"],
                    f"{arm}/{suffix}",
                    k,
                    ranking[:k],
                    ranking,
                    row["embedding_ms"] + result["search_ms"],
                    budget=budget,
                )
            )
    return trials


def run(output: Path, cache: Path) -> None:
    offline()
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    dev = development()
    if not (RESULTS / "a-dev" / "factorial-contrasts-v1.json").exists():
        raise ValueError("Complete and score Stage A before Stage B.")
    qdrant = client()
    try:
        before = production_state(qdrant)
        if before != read_checkpoint(RESULTS / "a-dev" / "verified-state.json"):
            raise ValueError("Production state differs from verified Stage A.")
        embed = load_embeddings(64)
        sources, collections, structure, preprocessing_ms = inventory(dev, embed)
        frozen = dict(production_vectors(qdrant, collections[CONTROL]))
        texts = {(document.source, document.path): body for document, body in sources}
        qids = list(dev.dataset.queries)
        random.Random(SEED).shuffle(qids)
        index_provenance = {
            **dev.provenance,
            "normalized_float32": True,
            "batch_size": 64,
            "engine": "numpy exact cosine",
        }
        manifest = {
            "version": 1,
            **index_provenance,
            "configurations": INDEX_SETTINGS,
            "limits": LIMITS,
            "candidate_depth": CANDIDATES,
            "parent_target": 450,
            "parent_policy": "First matching child rank; one return per adjacent parent; exact source body.",
            "context_policy": "Whole passage prefix; stop at the first passage exceeding the budget.",
            "runtime": retrieval_runtime(),
            "production_before": before,
            "seed": SEED,
        }
        fingerprint = content_fingerprint(manifest)
        checkpoint(output / "manifest.json", manifest)
        if not (output / "preprocessing.json").exists():
            checkpoint(
                output / "preprocessing.json",
                {
                    "preprocessing_ms": preprocessing_ms,
                    "structural_oversize_blocks": structure.overlong_blocks,
                },
            )
        indexes: dict[str, DenseIndex] = {}
        reusable: dict[str, Matrix] = {}
        for arm, passages in collections.items():
            print(
                f"Building or verifying isolated collection {arm} ({len(passages)} passages)",
                flush=True,
            )
            with threadpool_limits(limits=1, user_api="blas"):
                indexes[arm], details = open_index(
                    cache / arm,
                    passages,
                    embed,
                    reusable,
                    {**index_provenance, **INDEX_SETTINGS[arm]},
                    frozen=frozen if arm == CONTROL else None,
                )
            checkpoint(
                output / "indexes" / f"{arm}.json",
                {
                    **details,
                    **checked_embeddings(embed, passages),
                    **source_audit(passages, dev, texts, embed.token_count),
                },
            )
        checkpoint(
            output / "indexes" / f"{PARENT}.json",
            {
                **source_audit(structure.parents, dev, texts, embed.token_count),
                "indexed_vectors": "enriched",
                "parents": len(structure.parents),
                "parent_text_bytes_utf8": sum(
                    len(p.text.encode()) for p in structure.parents.values()
                ),
            },
        )
        trials = []
        with threadpool_limits(limits=1, user_api="blas"):
            capture(
                dev.dataset.queries[qids[0]].question,
                embed,
                indexes,
                structure.parent_by_child,
                SEED,
            )
            for position, qid in enumerate(qids):
                path = output / "queries" / f"{qid}.json.gz"
                if path.exists():
                    row = replay_checkpoint(path, fingerprint)
                else:
                    row = {
                        "query_id": qid,
                        "manifest_sha256": fingerprint,
                        **capture(
                            dev.dataset.queries[qid].question,
                            embed,
                            indexes,
                            structure.parent_by_child,
                            SEED + position,
                        ),
                    }
                    checkpoint(path, row)
                trials.extend(trials_from_capture(row))
        after = production_state(qdrant)
        if before != after:
            raise ValueError("Production state changed during Stage B.")
        checkpoint(output / "verified-state.json", after)
        print(
            f"Captured {len(trials)} query comparisons. Building the rank-blind review pool.",
            flush=True,
        )
        passages = {
            key: passage
            for collection in (*collections.values(), structure.parents)
            for key, passage in collection.items()
        }
        wanted = {
            point_id for trial in trials for point_id in trial.final + trial.candidates
        }
        review = Review(
            dev, {key: passages[key] for key in sorted(wanted)}, embed.token_count
        )
        analyze(
            output,
            review,
            trials,
            f"{CONTROL}/k5",
            {**dev.provenance, "capture_manifest_sha256": fingerprint},
        )
    finally:
        qdrant.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "b-chunking")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    run(args.output, args.cache)
