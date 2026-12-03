"""Capture independent retrieval branches and score their shared return pool."""

import argparse
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter

from threadpoolctl import threadpool_limits

from app.ingestion.ingest import load_embeddings
from eval.retrieval_study.decompose import dynamic, emphasized, fixed, merge
from eval.retrieval_study.freeze_static import frozen_manifest, runtime
from eval.retrieval_study.oracle import quality
from eval.retrieval_study.review_tools import outside_scope
from eval.retrieval_study.static_validation import (
    OUTPUT,
    aggregate,
    ledger,
    read_passages,
    relevance,
)
from eval.run_evidence import content_fingerprint, retrieval_runtime
from eval.static_retrieval.algorithm_experiment import SELECTED_INDEX, selected_index
from eval.static_retrieval.algorithms import score_fusion
from eval.static_retrieval.baseline import StaticRetriever, load_config
from eval.static_retrieval.chunk_experiment import CACHE
from eval.static_retrieval.chunking import Structured, expanded
from eval.static_retrieval.common import (
    SEED,
    Development,
    checkpoint,
    development,
    offline,
    read_checkpoint,
    replay_checkpoint,
)
from eval.static_retrieval.index import Ranking
from eval.static_retrieval.passages import fit_context
from eval.static_retrieval.score import PRIMARY, Review, Trial, paired

METHODS = (
    "static",
    "fixed-multi",
    "fixed-multi-parent",
    "fixed-decomposition",
    "fixed-coverage",
    "dynamic-decomposition",
    "dynamic-coverage",
    "gold-decomposition",
)
DEPLOYABLE = (
    "fixed-decomposition",
    "fixed-coverage",
    "dynamic-decomposition",
    "dynamic-coverage",
)
POLICY = {
    "max_calls": 2,
    "depth_per_call": 20,
    "max_branch_candidates": 40,
    "reranked_candidates": 0,
    "context_cap": 1200,
    "maximum_passages": 8,
    "comparator": "fixed-multi",
    "gate_b": {
        "minimum_gain": 0.03,
        "minimum_materially_improved_queries": 5,
        "material_gain": 0.2,
        "requires_effect_vs": ["static", "fixed-multi"],
        "mean_coverage_loss_allowed": 0,
    },
    "gate_c_prerequisite": "Gate B passes and the remaining failures show a concrete reason that a further workflow operation can resolve them under comparable resource limits.",
    "query_policy": "Every replay branch starts with the unchanged original question. Focus repeats one exact query span once; the gold condition may append pinned source hints.",
    "merge": "Parent RRF with constant 60; alternate one parent per branch at each rank for coverage sensitivity. Fixed multi-search uses the original question in lexical and dense child indexes and score fusion before parent expansion.",
    "reporting": "Lexical emphasis uses no external model. The retrospective gold condition is a deliberately bounded diagnostic, not exhaustive or deployable.",
}


@dataclass(frozen=True)
class Branch:
    mode: str
    question: str
    focus: str = ""


def gold_focus(
    dev: Development, qid: str, missing: list[str], structure: Structured
) -> list[str]:
    """Use only pinned headings, requirement IDs and named sources as diagnostic hints."""
    query = dev.dataset.queries[qid]
    units = dev.dataset.clause_units()
    groups = (
        missing
        or sorted(
            name for name, group in query.groups.items() if group.role == "required"
        )[:2]
    )
    hints = []
    for group_id in sorted(groups):
        for option in query.groups[group_id].alternatives:
            for clause_id in sorted(option.content):
                unit = units[clause_id]
                if unit.asvs:
                    hint = f"ASVS {unit.asvs.identifier}"
                else:
                    clause = unit.clauses[clause_id]
                    parent = next(
                        (
                            parent
                            for parent in structure.parents.values()
                            if parent.document == unit.document
                            and parent.span.contains(clause)
                        ),
                        None,
                    )
                    filename = (
                        Path(unit.document.path)
                        .stem.replace("_Cheat_Sheet", "")
                        .replace("_", " ")
                    )
                    hint = f"{filename} {parent.heading if parent else ''}".strip()
                if hint not in hints:
                    hints.append(hint)
                break
            break
    if not hints:
        return []
    if len(hints) == 1:
        return ["", hints[0]]
    return [" ".join(hints[::2]), " ".join(hints[1::2])]


def branches(
    method: str, question: str, idf: dict, hints: list[str]
) -> tuple[list[Branch], str | None]:
    if method == "static":
        return [Branch("lexical", question)], None
    if method in ("fixed-multi", "fixed-multi-parent"):
        return [Branch("lexical", question), Branch("dense", question)], None
    if method == "gold-decomposition":
        return [
            Branch("lexical", emphasized(question, focus), focus) for focus in hints
        ] or [Branch("lexical", question)], None
    split = fixed(question) if method.startswith("fixed") else dynamic(question, idf)
    if split is None:
        return [Branch("lexical", question)], None
    return [
        Branch("lexical", emphasized(question, focus), focus)
        for focus in (split.left, split.right)
    ], split.boundary


def measure(
    method: str, question: str, retriever, dense, embedding, hints: list[str]
) -> dict:
    started = perf_counter()
    plan, boundary = branches(method, question, retriever.index.idf, hints)
    decomposition_ms = (perf_counter() - started) * 1000
    starts = []
    children: list[Ranking] = []
    for branch in plan:
        start = perf_counter()
        if branch.mode == "dense":
            ranking = dense.search(
                embedding.embed_query(branch.question), POLICY["depth_per_call"]
            )
        else:
            ranking = retriever.index.search(
                branch.question, depth=POLICY["depth_per_call"]
            )
        starts.append((perf_counter() - start) * 1000)
        children.append(ranking)
    started = perf_counter()
    parents = [expanded(ranking, retriever.parent_by_child) for ranking in children]
    if method == "fixed-multi":
        pooled = expanded(
            score_fusion(children[1], children[0]), retriever.parent_by_child
        )
    else:
        pooled = merge(parents, "interleave" if method.endswith("coverage") else "rrf")
    final = fit_context(
        (key for key, _ in pooled),
        retriever.tokens.__getitem__,
        POLICY["maximum_passages"],
        POLICY["context_cap"],
    )
    merge_ms = (perf_counter() - started) * 1000
    actual_calls = len(plan)
    processed = sum(len(row) for row in children)
    if (
        actual_calls > POLICY["max_calls"]
        or processed > POLICY["max_branch_candidates"]
    ):
        raise ValueError("Decomposition exceeded its declared work allowance.")
    return {
        "branches": [asdict(branch) for branch in plan],
        "boundary": boundary,
        "child_rankings": children,
        "parent_rankings": parents,
        "merged": pooled,
        "final": final,
        "calls": actual_calls,
        "processed": processed,
        "reranked_candidates": 0,
        "decomposition_ms": decomposition_ms,
        "branch_ms": starts,
        "merge_ms": merge_ms,
        "rerank_ms": 0,
        "latency_ms": decomposition_ms + sum(starts) + merge_ms,
        "cross_branch_duplicates": sum(len(row) for row in parents)
        - len({key for row in parents for key, _ in row}),
        "original_question_preserved": all(
            branch.question.startswith(question) for branch in plan
        ),
    }


def capture(output: Path) -> None:
    offline()
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    stage_d = output / "d-oracle"
    if not read_checkpoint(stage_d / "summary.json")["decomposition_justified"]:
        raise ValueError(
            "The recorded residual-failure gate did not permit decomposition."
        )
    frozen = output / "c-frozen"
    freeze = frozen_manifest(frozen)
    dev = development()
    stage_d_rows = read_checkpoint(stage_d / "per-query.json.gz")
    config = load_config(frozen / "selected.json")
    directory = output / "e-decomposition"
    checkpoint(directory / "policy.json", POLICY | {"methods": METHODS})
    embed = load_embeddings(64)
    structure, dense, index = selected_index(dev, embed, CACHE / SELECTED_INDEX)
    retriever = StaticRetriever(config, structure, embed.token_count)
    manifest = {
        **dev.provenance,
        "static_manifest_sha256": content_fingerprint(freeze),
        "oracle_manifest_sha256": content_fingerprint(
            read_checkpoint(stage_d / "manifest.json")
        ),
        "policy_sha256": content_fingerprint(POLICY | {"methods": METHODS}),
        "dense_index_sha256": index["vectors_sha256"],
        "seed": SEED,
        "runtime": runtime() | retrieval_runtime(),
        "gold_recipe": "Missing frozen groups, sorted group IDs, first deterministic alternative and content clause. Deduplicate headings and distribute hints across two branches.",
    }
    key = content_fingerprint(manifest)
    checkpoint(directory / "manifest.json", manifest)
    qids = sorted(dev.dataset.queries)
    random.Random(SEED).shuffle(qids)
    wanted = set()
    with threadpool_limits(limits=1, user_api="blas"):
        warm = dev.dataset.queries[qids[0]].question
        measure("fixed-multi", warm, retriever, dense, embed, [])
        for position, qid in enumerate(qids):
            path = directory / "queries" / f"{qid}.json.gz"
            if path.exists():
                row = replay_checkpoint(path, key)
            else:
                question = dev.dataset.queries[qid].question
                order = list(METHODS)
                random.Random(SEED + position).shuffle(order)
                hints = gold_focus(
                    dev, qid, stage_d_rows[qid]["static"]["final_misses"], structure
                )
                methods = {
                    method: measure(method, question, retriever, dense, embed, hints)
                    for method in order
                }
                expected = replay_checkpoint(
                    frozen / "queries" / path.name, content_fingerprint(freeze)
                )
                if methods["static"]["final"] != expected["final_ids"] or methods[
                    "static"
                ]["child_rankings"][0] != [
                    tuple(hit) for hit in expected["child_ranking"]
                ]:
                    raise ValueError(
                        "The no-decomposition arm differs from the frozen baseline."
                    )
                row = {
                    "query": qid,
                    "execution_order": order,
                    "methods": methods,
                    "manifest_sha256": key,
                }
                checkpoint(path, row)
                print(f"Captured {qid} ({position + 1}/50)", flush=True)
            wanted.update(
                point_id
                for method in row["methods"].values()
                for point_id, _ in method["merged"]
            )
    checkpoint(
        directory / "passages.json.gz",
        {
            key: asdict(structure.parents[key])
            | {
                "document": structure.parents[key].document.model_dump(),
                "span": structure.parents[key].span.model_dump(),
                "tokens": retriever.tokens[key],
            }
            for key in sorted(wanted)
        },
    )


def pool(output: Path) -> None:
    directory = output / "e-decomposition"
    base_directory = output / "a-annotations"
    dev = development()
    passages, tokens = read_passages(directory)
    review = Review(
        dev, passages, {p.text: tokens[key] for key, p in passages.items()}.__getitem__
    )
    manifest = content_fingerprint(read_checkpoint(directory / "manifest.json"))
    old_labels = read_checkpoint(base_directory / "judgments-v1.json.gz")
    new_pairs = {
        (qid, key)
        for qid in dev.dataset.queries
        for arm in replay_checkpoint(
            directory / "queries" / f"{qid}.json.gz", manifest
        )["methods"].values()
        for key in arm["final"]
        if key not in old_labels[qid]
    }
    new_labels = review.expand(new_pairs)
    queue = []
    for qid, key in sorted(
        new_pairs,
        key=lambda pair: content_fingerprint(["decomposition-review-v1", *pair]),
    ):
        record = new_labels[qid][key]
        if record["label"] == "unjudged":
            if reason := outside_scope(qid, record["source"], dev):
                record.update(
                    label="irrelevant",
                    reason=reason,
                    provenance="document and grouped source authority rule",
                )
                continue
            passage = passages[key]
            queue.append(
                {
                    "review_id": len(queue) + 1,
                    "query": qid,
                    "id": key,
                    "question": dev.dataset.queries[qid].question,
                    "source": record["source"],
                    "heading": passage.heading,
                    "text": passage.text,
                }
            )
    for qid, additions in new_labels.items():
        old_labels[qid].update(additions)
    checkpoint(directory / "initial-judgments.json.gz", old_labels)
    checkpoint(directory / "blind-queue.json.gz", queue)
    print(
        f"{len(new_pairs)} newly surfaced returns; {len(queue)} require additional semantic review."
    )


def assess(rows: list[dict], gate: dict) -> dict:
    by = {(row["query"], row["arm"]): row for row in rows}
    qids = sorted({row["query"] for row in rows})
    comparisons = {}
    qualifying = []
    for method in METHODS:
        contrasts = {}
        for ref in ("static", "fixed-multi", "fixed-multi-parent"):
            pairs = [(by[qid, method], by[qid, ref]) for qid in qids]
            coverage = {
                name: paired(
                    [
                        left["metrics"][name] - right["metrics"][name]
                        for left, right in pairs
                        if left["metrics"][name] is not None
                        and right["metrics"][name] is not None
                    ]
                )
                for name in (*PRIMARY, "context_tokens")
            }
            affected = {"improved": [], "harmed": [], "material": []}
            for qid, (left, right) in zip(qids, pairs, strict=True):
                changes = [
                    a - b for a, b in zip(quality(left), quality(right), strict=True)
                ]
                if any(change > 0 for change in changes):
                    affected["improved"].append(qid)
                if any(change < 0 for change in changes):
                    affected["harmed"].append(qid)
                if max(changes) + 1e-10 >= gate["material_gain"]:
                    affected["material"].append(qid)
            contrasts[ref] = {"paired": coverage, **affected}
        comparisons[method] = contrasts
        if method in DEPLOYABLE and all(
            max(contrasts[ref]["paired"][name]["mean_delta"] for name in PRIMARY)
            >= gate["minimum_gain"]
            and min(contrasts[ref]["paired"][name]["mean_delta"] for name in PRIMARY)
            >= -gate["mean_coverage_loss_allowed"]
            and len(contrasts[ref]["material"])
            >= gate["minimum_materially_improved_queries"]
            for ref in gate["requires_effect_vs"]
        ):
            qualifying.append(method)
    return {
        "comparisons": comparisons,
        "gate_b_passed": bool(qualifying),
        "qualifying": qualifying,
    }


def score(output: Path) -> None:
    directory = output / "e-decomposition"
    dev = development()
    passages, tokens = read_passages(directory)
    review = Review(
        dev, passages, {p.text: tokens[key] for key, p in passages.items()}.__getitem__
    )
    labels = ledger(directory)
    checkpoint(directory / "judgments-v1.json.gz", labels)
    fingerprint = content_fingerprint(read_checkpoint(directory / "manifest.json"))
    scores, counts = [], Counter()
    for qid in sorted(dev.dataset.queries):
        captured = replay_checkpoint(
            directory / "queries" / f"{qid}.json.gz", fingerprint
        )
        comparable = {
            key for arm in captured["methods"].values() for key in arm["final"]
        }
        pool_labels = [labels[qid][key]["label"] for key in comparable]
        counts.update(pool_labels)
        for arm, rank in captured["methods"].items():
            ranking = tuple(k for k, _ in rank["merged"])
            row = review.evaluate(
                Trial(
                    qid,
                    arm,
                    POLICY["maximum_passages"],
                    ranking,
                    ranking,
                    rank["latency_ms"],
                    budget=POLICY["context_cap"],
                ),
                labels[qid],
            )
            if row["scored_final"] != rank["final"]:
                raise ValueError(
                    "Replayed context policy differs from the captured return."
                )
            scores.append(
                row
                | {
                    "limit": "matched",
                    "unit": "parent",
                    "relevance": relevance(
                        [labels[qid][key]["label"] for key in rank["final"]],
                        pool_labels,
                        POLICY["maximum_passages"],
                    ),
                    "candidate_ms": sum(rank["branch_ms"]),
                    "rerank_ms": rank["rerank_ms"],
                    "processed": rank["processed"],
                    "calls": rank["calls"],
                    "decomposition_ms": rank["decomposition_ms"],
                    "merge_ms": rank["merge_ms"],
                    "cross_branch_duplicates": rank["cross_branch_duplicates"],
                    "boundary": rank["boundary"],
                    "original_question_preserved": rank["original_question_preserved"],
                }
            )
    checkpoint(directory / "scores.json.gz", scores)
    report = assess(scores, POLICY["gate_b"])
    single_step = read_checkpoint(output / "d-oracle" / "per-query.json.gz")
    oracle_comparisons = {}
    overhead = {}
    for arm in METHODS:
        group = [row for row in scores if row["arm"] == arm]
        oracle_comparisons[arm] = {
            name: {
                metric: paired(
                    [
                        row["metrics"][metric] - comparator["metrics"][metric]
                        for row in group
                        if (comparator := single_step[row["query"]][name])
                        and row["metrics"][metric] is not None
                        and comparator["metrics"][metric] is not None
                    ],
                    draws=2048,
                )
                for metric in (*PRIMARY, "context_tokens")
            }
            for name in ("matched", "bounded")
        }
        overhead[arm] = {
            metric: mean(row[metric] for row in group)
            for metric in (
                "decomposition_ms",
                "candidate_ms",
                "merge_ms",
                "rerank_ms",
                "cross_branch_duplicates",
            )
        }
        overhead[arm]["queries_with_two_calls"] = sum(
            row["calls"] == 2 for row in group
        )
        overhead[arm]["original_questions_preserved"] = sum(
            row["original_question_preserved"] for row in group
        )
    checkpoint(
        directory / "summary.json",
        report
        | {
            "judgment_snapshot_sha256": content_fingerprint(labels),
            "pool_labels": dict(counts),
            "arms": aggregate(scores),
            "oracle_anchor_comparisons": oracle_comparisons,
            "overhead": overhead,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("capture", "pool", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    {"capture": capture, "pool": pool, "score": score}[args.step](args.output)
