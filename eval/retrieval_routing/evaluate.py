"""Score rule choices over the verified one-search captures and frozen judgments."""

import argparse
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median, quantiles

from eval.retrieval_routing.opportunities import OUTPUT, STRATEGIES
from eval.retrieval_routing.rules import RULES
from eval.retrieval_study.oracle import preserving, quality
from eval.retrieval_study.static_validation import OUTPUT as PRIOR
from eval.retrieval_study.static_validation import relevance
from eval.run_evidence import content_fingerprint, latency_summary
from eval.static_retrieval.common import (
    SEED,
    checkpoint,
    read_checkpoint,
    replay_checkpoint,
)
from eval.static_retrieval.score import PRIMARY, paired


@dataclass(frozen=True)
class Study:
    oracle: dict
    observations: dict
    decisions: dict
    grades: dict
    manifest: dict


def load_study(output: Path) -> Study:
    directory = output / "c-rules"
    manifest = read_checkpoint(directory / "manifest.json")
    oracle = read_checkpoint(PRIOR / "d-oracle" / "per-query.json.gz")
    snapshot = read_checkpoint(PRIOR / "a-annotations" / "judgments-v1.json.gz")
    parity = read_checkpoint(directory / "parity.json")
    if (
        content_fingerprint(snapshot) != manifest["judgment_snapshot_sha256"]
        or content_fingerprint(oracle) != manifest["oracle_sha256"]
        or set(parity["queries"]) != set(oracle)
    ):
        raise ValueError(
            "Routing evaluation differs from the validated rankings or judgments."
        )
    key = content_fingerprint(manifest)
    observations, decisions, grades = {}, {}, {}
    for qid, entry in oracle.items():
        rows = [
            replay_checkpoint(directory / "search" / f"{i}-{qid}.json.gz", key)[
                "strategies"
            ]
            for i in range(manifest["repeats"])
        ]
        observations[qid] = {
            name: [row[name]["ns"] for row in rows] for name in STRATEGIES
        }
        decisions[qid] = replay_checkpoint(
            directory / "decisions" / f"{qid}.json.gz", key
        )["rules"]
        catalog = [arm for arm in entry["catalog"] if arm["arm"] in STRATEGIES]
        pools = {
            unit: sorted(
                {
                    point
                    for row in catalog
                    if row["unit"] == unit
                    for point in row["scored_final"]
                }
            )
            for unit in ("chunk", "parent")
        }
        grades[qid] = {}
        for arm in catalog:
            final = arm["scored_final"]
            if any(row[arm["arm"]]["final"] != final for row in rows):
                raise ValueError(
                    "A fresh returned passage differs from the adjudicated pool."
                )
            relevant = [snapshot[qid][point]["label"] for point in final]
            ideal = [snapshot[qid][point]["label"] for point in pools[arm["unit"]]]
            if "unjudged" in ideal:
                raise ValueError("The routing return pool contains open labels.")
            grades[qid][arm["arm"]] = relevance(relevant, ideal, 8)
    return Study(oracle, observations, decisions, grades, manifest)


def selected(
    study: Study, qid: str, strategy: str, *, recipe: str | None = None
) -> dict:
    entry = study.oracle[qid]
    result = next(row for row in entry["catalog"] if row["arm"] == strategy)
    base = entry["static"]
    samples = study.observations[qid][strategy]
    decision = study.decisions[qid][recipe] if recipe is not None else None
    if decision and decision["strategy"] != strategy:
        raise ValueError("Stored decision and requested strategy differ.")
    # Component timing is paired by query. It models local orchestration rather than API transport.
    route_ns = median(decision["ns"]) if decision else 0
    rule_ns = median(decision["rule_only_ns"]) if decision else 0
    delta = {
        name: result["metrics"][name] - base["metrics"][name]
        if base["metrics"][name] is not None
        else None
        for name in (*PRIMARY, "context_tokens")
    }
    regret = {
        name: entry["matched"]["metrics"][name] - result["metrics"][name]
        if result["metrics"][name] is not None
        else None
        for name in PRIMARY
    }
    if not preserving(result, base):
        outcome = "degraded"
    elif quality(result) == quality(base):
        outcome = "unchanged"
    else:
        outcome = "improved"
    return {
        "query": qid,
        "strategy": strategy,
        "recipe": recipe,
        "unit": result["unit"],
        "metrics": result["metrics"],
        "relevance": study.grades[qid][strategy],
        "quality_delta": delta,
        "signed_regret": regret,
        "outcome": outcome,
        "matches_oracle_quality": quality(result) == quality(entry["matched"]),
        "material_improvement": outcome == "improved"
        and any(
            delta[key] is not None and delta[key] >= 0.2 - 1e-10 for key in PRIMARY
        ),
        "final": result["scored_final"],
        "candidate_order": result["candidate_order"],
        "latency_ns": {
            "retrieval": samples,
            "feature_and_rule": route_ns,
            "rule_only": rule_ns,
            "combined": [value + route_ns for value in samples],
        },
        "latency_delta_ms": (
            median(samples) + route_ns - median(study.observations[qid]["bm25"])
        )
        / 1_000_000,
    }


def cluster_interval(
    values: dict[str, float], groups: dict[str, str], draws: int = 4096
) -> list[float] | None:
    clustered = defaultdict(list)
    for qid, delta in sorted(values.items()):
        clustered[groups[qid]].append(delta)
    population = [(sum(samples), len(samples)) for samples in clustered.values()]
    if not population:
        return None
    rng = random.Random(SEED)
    replicates = []
    for _ in range(draws):
        sample = rng.choices(population, k=len(population))
        replicates.append(
            sum(total for total, _ in sample) / sum(size for _, size in sample)
        )
    cuts = quantiles(replicates, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def summarize(rows: list[dict], groups: dict[str, str] | None = None) -> dict:
    comparisons = {}
    for metric in (*PRIMARY, "context_tokens"):
        deltas = {
            row["query"]: row["quality_delta"][metric]
            for row in rows
            if row["quality_delta"][metric] is not None
        }
        comparisons[metric] = paired(list(deltas.values()), draws=2048)
        if groups is not None:
            comparisons[metric]["grouped_ci95"] = cluster_interval(deltas, groups)
    latency = {
        key: latency_summary(
            [
                median(row["latency_ns"][key]) / 1_000_000
                if isinstance(row["latency_ns"][key], list)
                else row["latency_ns"][key] / 1_000_000
                for row in rows
            ]
        )
        for key in ("retrieval", "feature_and_rule", "rule_only", "combined")
    }
    per_query = {row["query"]: row["latency_delta_ms"] for row in rows}
    latency_pair = paired(list(per_query.values()), draws=2048)
    if groups is not None:
        latency_pair["grouped_ci95"] = cluster_interval(per_query, groups)
    grade = {}
    for unit in sorted({row["unit"] for row in rows}):
        subset = [row for row in rows if row["unit"] == unit]
        grade[unit] = {
            "queries": len(subset),
            **{
                metric: mean(row["relevance"][metric] for row in subset)
                for metric in ("p_low", "ndcg_low", "mrr_low", "coverage")
            },
        }
    regret = {
        key: mean(values)
        if (
            values := [
                row["signed_regret"][key]
                for row in rows
                if row["signed_regret"][key] is not None
            ]
        )
        else None
        for key in PRIMARY
    }
    return {
        "metrics": {
            key: mean(values)
            if (
                values := [
                    row["metrics"][key]
                    for row in rows
                    if row["metrics"][key] is not None
                ]
            )
            else None
            for key in (*PRIMARY, "context_tokens", "evidence_redundancy")
        },
        "conventional_metrics_by_ranking_unit": grade,
        "comparison_to_static": comparisons,
        "latency": latency,
        "paired_latency": latency_pair,
        "strategy_frequency": dict(Counter(row["strategy"] for row in rows)),
        "outcomes": dict(Counter(row["outcome"] for row in rows)),
        "material_wins": [row["query"] for row in rows if row["material_improvement"]],
        "degraded_queries": [
            row["query"] for row in rows if row["outcome"] == "degraded"
        ],
        "matches_oracle_quality": sum(row["matches_oracle_quality"] for row in rows)
        / len(rows),
        "signed_mean_regret": regret,
        "recall_headroom_fraction": comparisons["evidence_recall"]["mean_delta"]
        / (comparisons["evidence_recall"]["mean_delta"] + regret["evidence_recall"])
        if comparisons["evidence_recall"]["mean_delta"] + regret["evidence_recall"]
        else None,
    }


def exploratory(output: Path) -> None:
    study = load_study(output)
    qids = sorted(study.oracle)
    rng = random.Random(SEED)
    frequency = Counter(entry["matched"]["arm"] for entry in study.oracle.values())
    mode = min(
        STRATEGIES,
        key=lambda strategy: (-frequency[strategy], STRATEGIES.index(strategy)),
    )
    choices = {
        f"always-{name}": [selected(study, qid, name) for qid in qids]
        for name in STRATEGIES
    }
    choices.update(
        {
            name: [
                selected(
                    study, qid, study.decisions[qid][name]["strategy"], recipe=name
                )
                for qid in qids
            ]
            for name in RULES
            if name != "default"
        }
    )
    choices["uniform-random"] = [
        selected(study, qid, rng.choice(STRATEGIES)) for qid in qids
    ]
    choices["oracle-frequency-mode-diagnostic"] = [
        selected(study, qid, mode) for qid in qids
    ]
    directory = output / "c-rules"
    checkpoint(directory / "exploratory-per-query.json.gz", choices)
    checkpoint(
        directory / "exploratory-summary.json",
        {
            "capture_manifest_sha256": content_fingerprint(study.manifest),
            "diagnostic": "Fixed recipes on all development questions and seeded controls. Only the later grouped evaluation trains a recipe choice.",
            "frequency_mode": mode,
            "arms": {arm: summarize(rows) for arm, rows in choices.items()},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    exploratory(parser.parse_args().output)
