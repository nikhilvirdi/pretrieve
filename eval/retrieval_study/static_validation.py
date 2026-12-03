"""Build a blinded static review pool and replay archived retrieval under shared limits."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from math import log2
from pathlib import Path
from statistics import mean

from eval.evidence_mapping import verified_span, verify_mapping
from eval.evidence_schema import ChunkManifest, DocumentRef, Span
from eval.run_evidence import content_fingerprint, latency_summary
from eval.static_retrieval.baseline import load_config, open_tokenizer
from eval.static_retrieval.chunk_experiment import CONTROL
from eval.static_retrieval.chunking import structured_passages
from eval.static_retrieval.common import (
    RESULTS as STATIC,
)
from eval.static_retrieval.common import (
    Development,
    checkpoint,
    development,
    offline,
    read_checkpoint,
    replay_checkpoint,
)
from eval.static_retrieval.passages import (
    Passage,
    baseline_passages,
    documents,
    fit_context,
    verify_baseline,
)
from eval.static_retrieval.score import PRIMARY, Review, Trial, paired
from eval.static_retrieval.validate_baseline import reviewed_negatives

OUTPUT = STATIC.parent / "retrieval-study"
CAPS = (600, 800, 1000, 1200)
METHODS = (
    "dense",
    "dense-rerank20",
    "bm25",
    "hybrid",
    "rrf-pool10",
    "rrf",
    "rrf-pool40",
    "rrf-rerank20",
)


@dataclass(frozen=True)
class Run:
    query: str
    method: str
    unit: str
    ranked: tuple[str, ...]
    candidates: tuple[str, ...]
    latency_ms: float
    candidate_ms: float
    rerank_ms: float
    processed: int
    calls: int


def archives(dev: Development) -> tuple[list[Run], dict]:
    directories = {
        key: STATIC / name
        for key, name in (("b", "b-chunking"), ("c", "c-algorithms"), ("d", "d-static"))
    }
    manifests = {
        key: read_checkpoint(path / "manifest.json")
        for key, path in directories.items()
    }
    if any(
        manifest[key] != value
        for manifest in manifests.values()
        for key, value in dev.provenance.items()
    ):
        raise ValueError("Static archives differ from the development dataset.")
    parity = read_checkpoint(directories["b"] / "native-dense-parity-v1.json")
    if parity["exact_order_matches"] != {"k5": 50, "k8": 50}:
        raise ValueError("Original dense ranking parity is required.")
    hashes = {key: content_fingerprint(value) for key, value in manifests.items()}
    runs = []
    for query in sorted(dev.dataset.queries):
        records = {
            key: replay_checkpoint(path / "queries" / f"{query}.json.gz", hashes[key])
            for key, path in directories.items()
        }
        b, c, d = (records[k] for k in ("b", "c", "d"))
        row = b["arms"][CONTROL]
        rank = tuple(key for key, _ in row["ranking"])
        runs.append(
            Run(
                query,
                "original",
                "chunk",
                rank,
                rank,
                b["embedding_ms"] + row["search_ms"],
                row["search_ms"],
                0,
                len(rank),
                1,
            )
        )
        for method in METHODS:
            row = c["arms"][method]
            rank = tuple(key for key, _ in row["ordered_parents"])
            candidates = tuple(key for key, _ in row["candidate_parents"])
            if (
                method == "bm25"
                and tuple(key for key, _ in d["parent_ranking"]) != rank
            ):
                raise ValueError(
                    "The archived static entry point differs from BM25 capture."
                )
            runs.append(
                Run(
                    query,
                    method,
                    "parent",
                    rank,
                    candidates,
                    row["latency_ms"],
                    row["candidate_ms"],
                    row["rerank_ms"],
                    len(row["dense"]) + len(row["lexical"]),
                    bool(row["dense"]) + bool(row["lexical"]),
                )
            )
    return runs, hashes


def source_inventory(dev: Development):
    config = load_config()
    count = open_tokenizer(config)
    sources = list(documents())
    texts = {(ref.source, ref.path): text for ref, text in sources}
    original = baseline_passages(sources, count)
    verify_baseline(original, dev, sources)
    structure = structured_passages(
        sources,
        count,
        target=config.child_pack_target,
        maximum=config.child_content_limit,
        parent_target=config.parent_target,
    )
    return texts, original | structure.parents, count


def limits(method: str) -> list[tuple[str, int, int | None]]:
    return (
        [("depth5", 5, None), ("depth8", 8, None)]
        + [(f"cap{cap}", 20, cap) for cap in CAPS]
        + ([("frozen", 8, 1200)] if method == "bm25" else [])
    )


def blind_pool(output: Path) -> None:
    offline()
    dev = development()
    runs, hashes = archives(dev)
    texts, passages, count = source_inventory(dev)
    wanted = {key for row in runs for key in row.ranked + row.candidates}
    review = Review(dev, {key: passages[key] for key in sorted(wanted)}, count)
    audited, audit_hash = reviewed_negatives(STATIC / "c-algorithms")
    pairs = {
        (row.query, key)
        for row in runs
        for _, depth, cap in limits(row.method)
        for key in fit_context(
            row.ranked, lambda p: review.chunks[p].tokens, depth, cap
        )
    }
    labels = review.expand(pairs, audited)
    mapping = ChunkManifest(chunks=review.mappings | dev.mappings.chunks)
    # The frozen mapping wins on exact IDs so its historical fragment choices stay intact.
    verify_mapping(
        dev.dataset, mapping, lambda ref: texts[ref.source, ref.path].encode()
    )
    for key in wanted:
        passage = passages[key]
        if (
            verified_span(
                texts[passage.document.source, passage.document.path], passage.span
            )
            != passage.body
        ):
            raise ValueError("Reconstructed passage differs from the source.")
    directory = output / "a-annotations"
    checkpoint(
        directory / "manifest.json",
        {
            **dev.provenance,
            "archives": hashes,
            "prior_review_sha256": audit_hash,
            "limits": {name: limits(name) for name in ("original", *METHODS)},
            "source_audit": {
                "passages": len(wanted),
                "required_conditions": sum(
                    len(q.required_conditions or {})
                    for q in dev.dataset.queries.values()
                ),
                "alternative_groups": sum(
                    len(query.groups) for query in dev.dataset.queries.values()
                ),
            },
        },
    )
    checkpoint(directory / "runs.json.gz", [asdict(row) for row in runs])
    checkpoint(
        directory / "passages.json.gz",
        {
            key: asdict(passages[key])
            | {
                "document": passages[key].document.model_dump(),
                "span": passages[key].span.model_dump(),
                "tokens": review.chunks[key].tokens,
            }
            for key in sorted(wanted)
        },
    )
    checkpoint(directory / "initial-judgments.json.gz", labels)
    queue = []
    for query, key in sorted(
        pairs, key=lambda pair: content_fingerprint(["relevance-study-v1", *pair])
    ):
        if labels[query][key]["label"] != "unjudged":
            continue
        passage = passages[key]
        queue.append(
            {
                "review_id": len(queue) + 1,
                "query": query,
                "id": key,
                "question": dev.dataset.queries[query].question,
                "source": passage.document.model_dump(),
                "heading": passage.heading,
                "text": passage.text,
            }
        )
    checkpoint(directory / "blind-queue.json.gz", queue)
    print(f"{len(pairs)} distinct final pairs; {len(queue)} require semantic review.")


def read_passages(directory: Path) -> tuple[dict[str, Passage], dict[str, int]]:
    saved = read_checkpoint(directory / "passages.json.gz")
    passages = {
        key: Passage(
            key,
            DocumentRef.model_validate(row["document"]),
            Span.model_validate(row["span"]),
            row["body"],
            row["heading"],
            row["prefix"],
        )
        for key, row in saved.items()
    }
    return passages, {key: row["tokens"] for key, row in saved.items()}


def ledger(directory: Path) -> dict:
    queue = read_checkpoint(directory / "blind-queue.json.gz")
    base = read_checkpoint(directory / "initial-judgments.json.gz")
    used = set()
    for path in sorted((directory / "review").glob("*.json")):
        batch = read_checkpoint(path)
        if batch["queue_sha256"] != content_fingerprint(queue):
            raise ValueError(f"Review batch {path.name} refers to a different queue.")
        for item in batch["decisions"]:
            review_id = item["id"]
            if (
                not 1 <= review_id <= len(queue)
                or review_id in used
                or item["label"] not in ("relevant", "irrelevant", "unjudged")
                or not item["reason"].strip()
            ):
                raise ValueError(f"Invalid semantic review in {path.name}.")
            used.add(review_id)
            row = queue[review_id - 1]
            base[row["query"]][row["id"]].update(
                label=item["label"],
                reason=item["reason"],
                review_id=review_id,
                provenance=batch["reviewer"],
            )
    return base


def relevance(labels: list[str], pool: list[str], k: int) -> dict:
    """Binary passage metrics at K, with conservative bounds for open pool labels."""
    known = sum(label == "relevant" for label in labels)
    unknown = sum(label == "unjudged" for label in labels)
    ideal_known = sum(label == "relevant" for label in pool)
    ideal_open = sum(label == "unjudged" for label in pool)

    def dcg(ranks):
        return sum(1 / log2(rank + 1) for rank in ranks)

    positives = [i for i, label in enumerate(labels, 1) if label == "relevant"]
    possible = [i for i, label in enumerate(labels, 1) if label != "irrelevant"]
    low_ideal = dcg(range(1, min(k, ideal_known) + 1))
    high_ideal = dcg(range(1, min(k, ideal_known + ideal_open) + 1))
    return {
        "p_low": known / k,
        "p_high": (known + unknown) / k,
        "mrr_low": 1 / positives[0] if positives else 0.0,
        "mrr_high": 1 / possible[0] if possible else 0.0,
        "ndcg_low": dcg(positives) / high_ideal if high_ideal else 0.0,
        "ndcg_high": min(dcg(possible) / low_ideal, 1.0)
        if low_ideal
        else float(bool(possible)),
        "coverage": (len(labels) - unknown) / len(labels) if labels else 1.0,
    }


def score_rows(
    runs: list[Run], review: Review, judgments: dict, *, fixed: bool, budgeted: bool
) -> list[dict]:
    pool = defaultdict(set)
    for run in runs:
        boundaries = limits(run.method)
        for name, k, cap in boundaries:
            if (name.startswith("depth") and fixed) or (
                not name.startswith("depth") and budgeted
            ):
                pool[run.query, run.unit].update(
                    fit_context(run.ranked, lambda p: review.chunks[p].tokens, k, cap)
                )
    rows = []
    for run in runs:
        for name, depth, cap in limits(run.method):
            if (
                name.startswith("depth")
                and not fixed
                or not name.startswith("depth")
                and not budgeted
            ):
                continue
            trial = Trial(
                run.query,
                run.method,
                depth,
                run.ranked,
                run.candidates,
                run.latency_ms,
                budget=cap,
            )
            row = review.evaluate(trial, judgments[run.query])
            ordered = [
                judgments[run.query][key]["label"] for key in row["scored_final"]
            ]
            same_unit = [
                judgments[run.query][key]["label"] for key in pool[run.query, run.unit]
            ]
            rows.append(
                row
                | {
                    "limit": name,
                    "unit": run.unit,
                    "passage_labels": ordered,
                    "relevance": relevance(ordered, same_unit, depth),
                    "candidate_ms": run.candidate_ms,
                    "rerank_ms": run.rerank_ms,
                    "processed": run.processed,
                    "calls": run.calls,
                }
            )
    return rows


def aggregate(rows: list[dict]) -> dict:
    arms = defaultdict(list)
    for row in rows:
        arms[row["limit"], row["arm"]].append(row)
    result = {}
    for (limit, arm), group in sorted(arms.items()):
        metrics = {
            key: mean(values)
            if (
                values := [
                    row["metrics"][key]
                    for row in group
                    if row["metrics"][key] is not None
                ]
            )
            else None
            for key in (
                *PRIMARY,
                "context_tokens",
                "evidence_redundancy",
                "candidate_evidence_recall",
            )
        }
        result[f"{limit}/{arm}"] = {
            "metrics": metrics,
            "unit": group[0]["unit"],
            "relevance": {
                key: mean(row["relevance"][key] for row in group)
                for key in group[0]["relevance"]
            },
            "latency": latency_summary([row["latency_ms"] for row in group]),
            **{
                key: mean(row[key] for row in group)
                for key in ("candidate_ms", "rerank_ms", "processed", "calls")
            },
        }
    return result


def pareto_fronts(summary: dict) -> dict[str, list[str]]:
    def axes(arm: dict) -> tuple[float, ...]:
        metrics = arm["metrics"]
        return (
            *[metrics[key] for key in PRIMARY],
            -metrics["context_tokens"],
            -arm["latency"]["median_ms"],
            -arm["processed"],
        )

    limits = sorted({name.split("/", 1)[0] for name in summary})
    fronts = {}
    for limit in limits:
        points = {
            name: axes(arm)
            for name, arm in summary.items()
            if name.split("/", 1)[0] == limit
        }
        fronts[limit] = [
            name
            for name, values in points.items()
            if not any(
                other != values
                and all(a >= b for a, b in zip(other, values, strict=True))
                for other in points.values()
            )
        ]
    return fronts


def prior_baseline_check(rows: list[dict], labels: dict) -> dict:
    prior = [
        row
        for row in read_checkpoint(STATIC / "d-static" / "scores-v1.json.gz")
        if row["arm"] == "bm25/k8-b1200"
    ]
    scores = []
    for row in prior:
        query = row["query"]
        unit_pool = {
            key
            for trial in rows
            if trial["query"] == query and trial["unit"] == "parent"
            for key in trial["scored_final"]
        }
        selected = row["scored_final"]
        scores.append(
            relevance(
                [labels[query][key]["label"] for key in selected],
                [labels[query][key]["label"] for key in (unit_pool | set(selected))],
                8,
            )
        )
    reference = {
        row["query"]: row["metrics"]
        for row in rows
        if row["arm"] == "original" and row["limit"] == "depth8"
    }
    matched = [row for row in rows if row["arm"] == "bm25" and row["limit"] == "depth8"]
    return {
        "ranked_passages": sum(len(row["scored_final"]) for row in prior),
        "relevance": {key: mean(row[key] for row in scores) for key in scores[0]},
        "paired_anchors_at_depth8": {
            key: paired(
                [
                    row["metrics"][key] - reference[row["query"]][key]
                    for row in matched
                    if row["metrics"][key] is not None
                ]
            )
            for key in PRIMARY
        },
    }


def scoring(output: Path, *, budgeted: bool) -> None:
    stage_a = output / "a-annotations"
    labels = (
        ledger(stage_a)
        if not budgeted
        else read_checkpoint(stage_a / "judgments-v1.json.gz")
    )
    if not budgeted:
        checkpoint(stage_a / "judgments-v1.json.gz", labels)
    passages, tokens = read_passages(stage_a)
    counts = {p.text: tokens[key] for key, p in passages.items()}
    review = Review(development(), passages, counts.__getitem__)
    runs = [Run(**row) for row in read_checkpoint(stage_a / "runs.json.gz")]
    rows = score_rows(runs, review, labels, fixed=not budgeted, budgeted=budgeted)
    directory = output / "b-budgets" if budgeted else stage_a
    checkpoint(directory / "scores.json.gz", rows)
    if not budgeted:
        checkpoint(
            directory / "prior-frozen-check.json", prior_baseline_check(rows, labels)
        )
    summary = aggregate(rows)
    if budgeted:
        comparisons = {}
        by = {(row["limit"], row["arm"], row["query"]): row for row in rows}
        for limit, method in sorted({(row["limit"], row["arm"]) for row in rows}):
            references = [(limit, "original"), (limit, "bm25")]
            if method in ("rrf-pool10", "rrf-pool40"):
                references.append((limit, "rrf"))
            if limit.startswith("cap") and int(limit[3:]) > CAPS[0]:
                references.append((f"cap{int(limit[3:]) - 200}", method))
            group = [
                row for row in rows if (row["limit"], row["arm"]) == (limit, method)
            ]
            comparisons[f"{limit}/{method}"] = {
                f"{reference_limit}/{reference_method}": {
                    key: paired(
                        [
                            row["metrics"][key] - previous["metrics"][key]
                            for row in group
                            if (
                                previous := by.get(
                                    (reference_limit, reference_method, row["query"])
                                )
                            )
                            and row["metrics"][key] is not None
                            and previous["metrics"][key] is not None
                        ],
                        draws=2048,
                    )
                    for key in (*PRIMARY, "context_tokens")
                }
                for reference_limit, reference_method in references
                if (reference_limit, reference_method, group[0]["query"]) in by
            }
        checkpoint(directory / "paired.json", comparisons)
    checkpoint(
        directory / "summary.json",
        {
            "snapshot_sha256": content_fingerprint(labels),
            "pool_labels": dict(
                Counter(
                    record["label"]
                    for records in labels.values()
                    for record in records.values()
                )
            ),
            "arms": summary,
            "pareto_fronts": pareto_fronts(summary),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("pool", "score-a", "score-b"))
    parser.add_argument("--output", default=OUTPUT, type=Path)
    args = parser.parse_args()
    if args.step == "pool":
        blind_pool(args.output)
    else:
        scoring(args.output, budgeted=args.step == "score-b")
