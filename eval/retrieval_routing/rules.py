"""Fixed, query-only routing recipes and preregistered evaluation constraints."""

from typing import Literal

from eval.retrieval_routing.features import QueryFeatures

Strategy = Literal["bm25", "dense", "original"]
Rule = Literal["default", "semantic", "structure", "combined", "conservative"]
RULES: tuple[Rule, ...] = (
    "default",
    "semantic",
    "structure",
    "combined",
    "conservative",
)

POLICY = {
    "version": 1,
    "work": {
        "calls": 1,
        "candidates": 20,
        "returned_passages": 8,
        "context_cap": 1200,
        "reranker": None,
    },
    "folds": 5,
    "material_recall_gain": 0.2,
    "rules": {
        "default": "Frozen BM25 parents.",
        "semantic": "Use dense parents for a non-identifier comparison or a non-identifier question with mean corpus IDF at most 3.0 and at most 10% OOV words.",
        "structure": "Use original dense chunks for questions with at least two explicit asks and 28 BM25 words, to test whether smaller returned passages pack facets better.",
        "combined": "Consider the structural rule first and semantic second. Keep BM25 for exact ASVS IDs if the structural rule did not apply.",
        "conservative": "Dense parents only for 8–26 words, a single ask, mean IDF at most 3.0, OOV at most 5%, and no explicit source, standard, conditional, numeric threshold or glossary cue.",
    },
    "rule_parameters": "Fixed engineering heuristics on generic wording and packing trade-offs. The absolute IDF cutoff of 3 is approximately the document-frequency scale of an ordinary term in this Okapi index. No threshold is tuned on the dev set.",
    "training_selection": {
        "minimum_switches": 3,
        "minimum_switch_groups": 2,
        "maximum_regressed_questions": 1,
        "prohibit_condition_regression": True,
        "prohibit_recall_loss_at_least": 0.5,
        "maximum_mean_context_increase_fraction": 0.05,
        "utility": "2× recall delta + 2× condition delta + aspect delta + 0.05× clipped fractional time saving − 0.05× positive fractional context increase. Average within each independent training group and then across groups. Penalize wrong high-regret switches with hard safety guards.",
        "recipe_ties": "Prefer default, then fewer switches and fixed recipe order.",
        "attribution": "Finite fixed recipes, outer-fold selection only. No preprocessing, threshold optimizer or learned model. Adding inner folds would repeat scoring the same fixed decisions and further thin positive support.",
    },
    "acceptance": {
        "minimum_recall_gain": 0.02,
        "minimum_material_wins": 3,
        "maximum_regressed_queries": 2,
        "minimum_positive_folds": 3,
        "maximum_recall_loss_on_one_fold": 0.05,
        "forbid_condition_regressions": True,
        "maximum_context_growth_fraction": 0.05,
        "maximum_p95_overhead_ms": 5,
        "minimum_latency_only_median_saving_fraction": 0.20,
        "minimum_latency_only_switches": 5,
        "minimum_latency_only_switch_folds": 3,
        "rationale": "Require recovery of at least 40% of the known 5-point recall ceiling, spread over three folds with strict condition protection. A separately admissible savings route must preserve all per-query anchored quality, save at least one fifth of median time and switch in three folds. These limits account for the small support and operational burden.",
    },
}


def route(rule: Rule, features: QueryFeatures) -> Strategy:
    if rule == "default":
        return "bm25"
    exact = bool(features.asvs_ids)
    structured = features.independent_asks >= 2 and features.tokens >= 28
    frequent = (
        features.mean_idf <= 3.0
        and features.oov_fraction <= 0.10
        and features.tokens >= 8
    )
    if rule in ("structure", "combined") and structured:
        return "original"
    if (
        rule in ("semantic", "combined")
        and not exact
        and (features.comparison or frequent)
    ):
        return "dense"
    if (
        rule == "conservative"
        and frequent
        and features.oov_fraction <= 0.05
        and features.tokens <= 26
        and features.independent_asks == 1
        and not (
            features.asvs
            or features.owasp
            or features.cheat_sheet
            or features.standards
            or features.conditional
            or features.threshold_count
            or features.glossary
        )
    ):
        return "dense"
    if rule not in RULES:
        raise ValueError("Unknown routing rule.")
    return "bm25"
