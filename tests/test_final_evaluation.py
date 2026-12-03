from types import SimpleNamespace

import pytest

from eval.final_evaluation.release import schedule
from eval.final_evaluation.statistics import groups, holm, paired


def test_final_schedule_balances_generation_and_rotates_first_arm():
    queries = {
        f"H{i:02d}": SimpleNamespace(attributes={"intent": f"intent-{i % 5}"})
        for i in range(60)
    }
    dataset = SimpleNamespace(queries=queries)
    selected, ordered = schedule(dataset)
    assert (selected, ordered) == schedule(dataset)
    assert all(
        len(qids) == 2
        and all(queries[qid].attributes["intent"] == intent for qid in qids)
        for intent, qids in selected.items()
    )
    assert len(ordered) == 60
    assert [sum(order[0] == arm for order in ordered.values()) for arm in "ABCD"] == [
        15
    ] * 4


def test_cluster_inference_preserves_paired_denominator_and_dependence():
    clause = SimpleNamespace(content={"same"}, conditions=set())
    dataset = SimpleNamespace(
        queries={
            "q1": SimpleNamespace(
                family="a", groups={"a": SimpleNamespace(alternatives=[clause])}
            ),
            "q2": SimpleNamespace(
                family="b", groups={"b": SimpleNamespace(alternatives=[clause])}
            ),
            "q3": SimpleNamespace(family="c", groups={}),
            "q4": SimpleNamespace(family="d", groups={}),
        }
    )
    cluster = groups(dataset)
    assert cluster["q1"] == cluster["q2"] != cluster["q3"]
    result = paired(
        {"q1": 1, "q2": 1, "q3": 0, "q4": None},
        {"q1": 0, "q2": 0, "q3": 1, "q4": 0},
        cluster,
    )
    assert result["n"] == 3
    assert result["clusters"] == 2
    assert result["delta"] == pytest.approx(1 / 3)
    assert result["p_value"] == 1
    assert (result["wins"], result["ties"], result["losses"]) == (2, 0, 1)


def test_holm_uses_only_available_tests_and_enforces_monotonicity():
    data = [{"p_value": 0.01}, {"p_value": 0.011}, {"p_value": 0.09}, {"p_value": None}]
    holm(data)
    assert [row.get("p_holm") for row in data] == [0.03, 0.03, 0.09, None]
