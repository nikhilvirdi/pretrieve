"""Select the rule recipe on training groups and evaluate each test question once."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from eval.retrieval_routing.evaluate import Study, load_study, selected, summarize
from eval.retrieval_routing.folds import assignment, groups
from eval.retrieval_routing.opportunities import OUTPUT
from eval.retrieval_routing.rules import POLICY, RULES, Rule
from eval.run_evidence import content_fingerprint, load_input
from eval.static_retrieval.common import (
    DEV,
    SEED,
    checkpoint,
    development,
    read_checkpoint,
)
from eval.static_retrieval.score import PRIMARY


def training_recipe(
    study: Study, train: list[str], group_map: dict[str, str]
) -> tuple[Rule, dict]:
    """Selection uses outcomes from train only; no feature fitting or threshold search."""
    settings = POLICY["training_selection"]
    by_recipe = {}
    for recipe in RULES:
        rows = [
            selected(
                study, qid, study.decisions[qid][recipe]["strategy"], recipe=recipe
            )
            for qid in train
        ]
        switches = [row for row in rows if row["strategy"] != "bm25"]
        switched_groups = {group_map[row["query"]] for row in switches}
        condition_losses = sum(
            (row["quality_delta"]["required_condition_coverage"] or 0) < 0
            for row in rows
        )
        regressions = sum(row["outcome"] == "degraded" for row in rows)
        min_recall_delta = min(row["quality_delta"]["evidence_recall"] for row in rows)
        context_growth = sum(
            row["quality_delta"]["context_tokens"] for row in rows
        ) / sum(
            study.oracle[qid]["static"]["metrics"]["context_tokens"] for qid in train
        )
        vetoes = []
        if recipe != "default":
            if (
                len(switches) < settings["minimum_switches"]
                or len(switched_groups) < settings["minimum_switch_groups"]
            ):
                vetoes.append("insufficient switch support")
            if condition_losses and settings["prohibit_condition_regression"]:
                vetoes.append("condition regression")
            if regressions > settings["maximum_regressed_questions"]:
                vetoes.append("too many query regressions")
            if min_recall_delta <= -settings["prohibit_recall_loss_at_least"]:
                vetoes.append("large recall loss")
            if context_growth > settings["maximum_mean_context_increase_fraction"]:
                vetoes.append("context growth")
        utilities = defaultdict(list)
        for row in rows:
            qid = row["query"]
            if recipe == "default":
                utilities[group_map[qid]].append(0.0)
                continue
            delta = row["quality_delta"]
            base_time = study.observations[qid]["bm25"]
            saving = max(
                -1.0,
                min(1.0, -row["latency_delta_ms"] / (median(base_time) / 1_000_000)),
            )
            extra_context = (
                max(delta["context_tokens"], 0)
                / study.oracle[qid]["static"]["metrics"]["context_tokens"]
            )
            utilities[group_map[qid]].append(
                2 * delta["evidence_recall"]
                + 2 * (delta["required_condition_coverage"] or 0)
                + delta["aspect_coverage"]
                + 0.05 * saving
                - 0.05 * extra_context
            )
        by_recipe[recipe] = {
            "switches": len(switches),
            "switch_groups": len(switched_groups),
            "regressions": regressions,
            "condition_losses": condition_losses,
            "context_growth_fraction": context_growth,
            "minimum_recall_delta": min_recall_delta,
            "vetoes": vetoes,
            "utility": mean(mean(values) for values in utilities.values()),
        }
    best = min(
        (recipe for recipe in RULES if not by_recipe[recipe]["vetoes"]),
        key=lambda recipe: (
            -by_recipe[recipe]["utility"],
            recipe != "default",
            by_recipe[recipe]["switches"],
            RULES.index(recipe),
        ),
    )
    return best, by_recipe


def assess(
    rows: list[dict], fold_rows: list[list[dict]], summary: dict, baseline: dict
) -> dict:
    gate = POLICY["acceptance"]
    fold_deltas = [
        mean(row["quality_delta"]["evidence_recall"] for row in fold)
        for fold in fold_rows
    ]
    non_baseline = [row for row in rows if row["strategy"] != "bm25"]
    condition_losses = [
        row["query"]
        for row in rows
        if (row["quality_delta"]["required_condition_coverage"] or 0) < 0
    ]
    p95_delta = (
        summary["latency"]["combined"]["p95_ms"]
        - baseline["latency"]["combined"]["p95_ms"]
    )
    median_saving = (
        1
        - summary["latency"]["combined"]["median_ms"]
        / baseline["latency"]["combined"]["median_ms"]
    )
    context_growth = (
        summary["metrics"]["context_tokens"] / baseline["metrics"]["context_tokens"] - 1
    )
    switched_folds = sum(
        any(row["strategy"] != "bm25" for row in fold) for fold in fold_rows
    )
    shared = {
        "conditions_preserved": not condition_losses
        or not gate["forbid_condition_regressions"],
        "context_within_limit": context_growth
        <= gate["maximum_context_growth_fraction"],
        "p95_within_limit": p95_delta <= gate["maximum_p95_overhead_ms"],
    }
    quality_path = shared | {
        "recall_gain": summary["comparison_to_static"]["evidence_recall"]["mean_delta"]
        >= gate["minimum_recall_gain"],
        "material_wins": len(summary["material_wins"]) >= gate["minimum_material_wins"],
        "regressions": len(summary["degraded_queries"])
        <= gate["maximum_regressed_queries"],
        "positive_folds": sum(delta > 0 for delta in fold_deltas)
        >= gate["minimum_positive_folds"],
        "worst_fold_safe": min(fold_deltas) >= -gate["maximum_recall_loss_on_one_fold"],
    }
    savings_path = shared | {
        "every_query_preserved": not summary["degraded_queries"],
        "median_time_saving": median_saving
        >= gate["minimum_latency_only_median_saving_fraction"],
        "switches": len(non_baseline) >= gate["minimum_latency_only_switches"],
        "switch_folds": switched_folds >= gate["minimum_latency_only_switch_folds"],
    }
    return {
        "passed": all(quality_path.values()) or all(savings_path.values()),
        "quality_path": quality_path,
        "savings_path": savings_path,
        "condition_loss_queries": condition_losses,
        "recall_delta_by_fold": fold_deltas,
        "switched_queries": len(non_baseline),
        "switched_folds": switched_folds,
        "p95_extra_ms": p95_delta,
        "fractional_median_saving": median_saving,
        "context_growth_fraction": context_growth,
    }


def run(output: Path) -> None:
    study = load_study(output)
    dev = development()
    stage_d = output / "d-supervised-screen"
    screen = read_checkpoint(output / "a-opportunities" / "summary.json")
    if screen["supervised_justified"]:
        raise ValueError(
            "The supervised feasibility decision requires a separate declared experiment."
        )
    checkpoint(
        stage_d / "decision.json",
        {
            "status": "skipped",
            "reason": "Only five materially improved query families exist before evidence grouping. Training and nested comparisons would be too sparse.",
            **screen,
        },
    )
    stage_e = output / "e-out-of-fold"
    proof, proof_hash = load_input(DEV / "verification.json")
    inherited = defaultdict(list)
    for flag in proof["isolation"]["references"]["historical"][
        "preserved_development_flags"
    ]:
        inherited[flag["new"]].append(flag["other"])
    component = groups(dev.dataset, inherited)
    folds = assignment(component, POLICY["folds"])
    checkpoint(
        stage_e / "folds.json",
        {
            "seed": SEED,
            "groups": component,
            "test_folds": folds,
            "historical_dependencies": dict(inherited),
            "development_verification_sha256": proof_hash,
            "grouping": "Connected components over family, topic, overlapping positive source spans and shared recorded historical references. Labels and features do not affect fold assignment.",
        },
    )
    checkpoint(
        stage_e / "manifest.json",
        {
            **dev.provenance,
            "capture_sha256": content_fingerprint(study.manifest),
            "judgment_snapshot_sha256": study.manifest["judgment_snapshot_sha256"],
            "policy_sha256": content_fingerprint(POLICY),
            "score_scope": "Fresh verified rankings joined with the existing source-anchored oracle metrics and complete judgments. Conventional metrics use their corresponding chunk or parent pools.",
            "ci": "Paired question bootstrap and paired bootstrap resampling whole connected components. No independent validation claim.",
        },
    )
    all_queries = sorted(study.oracle)
    baseline = summarize(
        [selected(study, qid, "bm25") for qid in all_queries], component
    )
    scored_folds = []
    for i, test in enumerate(folds):
        train = sorted(set(all_queries) - set(test))
        if {component[qid] for qid in train} & {component[qid] for qid in test}:
            raise ValueError("A dependency component crossed a fold boundary.")
        rule, candidates = training_recipe(study, train, component)
        rows = [
            selected(study, qid, study.decisions[qid][rule]["strategy"], recipe=rule)
            for qid in test
        ]
        checkpoint(
            stage_e / "folds" / f"{i}.json.gz",
            {
                "fold": i,
                "train": train,
                "test": test,
                "recipe": rule,
                "training_scores": candidates,
                "results": rows,
                "summary": summarize(rows, component),
            },
        )
        scored_folds.append(rows)
    results = [row for fold in scored_folds for row in fold]
    if Counter(row["query"] for row in results) != Counter(all_queries):
        raise ValueError("Expected one scored out-of-fold decision per query.")
    report = summarize(results, component)
    checkpoint(
        stage_e / "per-query.json.gz", sorted(results, key=lambda row: row["query"])
    )
    checkpoint(
        stage_e / "summary.json",
        {
            "selected_rules": dict(Counter(row["recipe"] for row in results)),
            "independent_groups": len(set(component.values())),
            "anchors": list(PRIMARY),
            "out_of_fold": report,
            "frozen_bm25": baseline,
            "gate_a": assess(results, scored_folds, report, baseline),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    run(parser.parse_args().output)
