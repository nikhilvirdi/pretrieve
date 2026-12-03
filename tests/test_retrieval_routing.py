from dataclasses import replace

from eval.retrieval_routing.evaluate import Study, cluster_interval
from eval.retrieval_routing.features import extract
from eval.retrieval_routing.folds import assignment, groups
from eval.retrieval_routing.out_of_fold import training_recipe
from eval.retrieval_routing.rules import RULES, route
from eval.static_retrieval.common import development


def test_query_features_distinguish_requirements_from_versions_and_capture_conditions():
    result = extract(
        "Under ASVS V4.4.1–4.4.4, what TLS checks apply at Level 2, and which limits apply after 30 days?",
        {"asvs": 4.0, "tls": 6.0},
    )
    assert result.asvs_ids == ("4.4.1", "4.4.4")
    assert result.levels == ("2",)
    assert result.threshold_count == 1
    assert result.independent_asks == 2
    assert result.mean_idf == 5.0
    assert extract("Which default changed in PHP 8.3.1?", {}).asvs_ids == ()
    assert extract("", {}).oov_fraction == 0


def test_rules_keep_the_default_for_exact_or_unsupported_queries():
    features = extract("How do these two common inputs compare for the service?", {})
    assert route("semantic", features) == "dense"
    assert route("semantic", replace(features, asvs_ids=("1.2.3",))) == "bm25"
    assert (
        route(
            "conservative",
            replace(features, mean_idf=2.0, oov_fraction=0.0, cheat_sheet=True),
        )
        == "bm25"
    )
    assert (
        route("conservative", replace(features, mean_idf=2.0, oov_fraction=0.0))
        == "dense"
    )
    assert (
        route("combined", replace(features, independent_asks=2, tokens=30))
        == "original"
    )
    assert route("default", features) == "bm25"


def test_fold_assignment_is_repeatable_and_isolates_inherited_components():
    dataset = development().dataset
    component = groups(
        dataset, {"D25": ["legacy"], "D26": ["legacy"], "D27": ["legacy"]}
    )
    assert component["D25"] == component["D26"] == component["D27"]
    result = assignment(component, 5)
    assert result == assignment(component, 5)
    assert sorted(qid for fold in result for qid in fold) == sorted(dataset.queries)
    for fold in result:
        assert {component[qid] for qid in fold}.isdisjoint(
            component[qid] for qid in set(dataset.queries) - set(fold)
        )


def test_cluster_bootstrap_keeps_shared_query_deltas_together():
    lower, upper = cluster_interval(
        {"a": 1.0, "b": 1.0, "c": -1.0}, {"a": "related", "b": "related", "c": "other"}
    )
    assert (lower, upper) == (-1.0, 1.0)


def test_training_selection_cannot_consult_held_out_outcomes(monkeypatch):
    train = ["a", "b", "c"]
    group_map = {qid: qid for qid in train + ["held_out"]}
    choices = {
        qid: {
            rule: {"strategy": "dense" if rule == "semantic" else "bm25"}
            for rule in RULES
        }
        for qid in train
    }
    outcome = {qid: {"static": {"metrics": {"context_tokens": 800}}} for qid in train}
    study = Study(
        outcome, {qid: {"bm25": [50_000_000]} for qid in train}, choices, {}, {}
    )

    def scored(_study, qid, strategy, *, recipe=None):
        assert qid in train
        switched = strategy == "dense"
        return {
            "query": qid,
            "strategy": strategy,
            "outcome": "unchanged",
            "latency_delta_ms": -25 if switched else 0,
            "quality_delta": {
                "evidence_recall": 0,
                "required_condition_coverage": 0,
                "aspect_coverage": 0,
                "context_tokens": 0,
            },
        }

    monkeypatch.setattr("eval.retrieval_routing.out_of_fold.selected", scored)
    recipe, scores = training_recipe(study, train, group_map)
    assert recipe == "semantic"
    assert scores["conservative"]["vetoes"] == ["insufficient switch support"]

    def condition_loss(_study, qid, strategy, *, recipe=None):
        result = scored(_study, qid, strategy, recipe=recipe)
        if qid == "b" and strategy == "dense":
            result["quality_delta"]["required_condition_coverage"] = -0.5
            result["outcome"] = "degraded"
        return result

    monkeypatch.setattr("eval.retrieval_routing.out_of_fold.selected", condition_loss)
    recipe, scores = training_recipe(study, train, group_map)
    assert recipe == "default"
    assert "condition regression" in scores["semantic"]["vetoes"]
