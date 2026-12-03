from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from qdrant_client.http.exceptions import ApiException

from app.models.plan import Plan, SearchMode
from eval.ablation import (
    CELLS,
    CHECKPOINT,
    FACTORS,
    REPLAY,
    Case,
    Hit,
    LocalSearch,
    Treatment,
    balanced_jobs,
    build_arms,
    execute,
    factorial_name,
    frozen_rows,
    interaction_rows,
    score,
    summarize,
    verify_parity,
)
from eval.report import read_results
from eval.run_eval import load_dataset
from eval.run_evidence import load_input


@pytest.fixture
def case():
    return Case(
        "Q1",
        "A synthetic retrieval query",
        "Q1",
        Plan(
            query_type="definition",
            doc_subset=["asvs"],
            top_k=7,
            search_mode="mmr",
            created_at=datetime(2026, 12, 2, tzinfo=UTC),
        ),
        ("a",),
        {
            "a": ("asvs", "control-a"),
            "same-a": ("asvs", "control-a"),
            "b": ("cheatsheets", "control-b"),
            "c": ("asvs", "control-c"),
            "d": ("asvs", "control-d"),
        },
    )


def hit(key):
    return Hit(key, 1.0, "asvs", "one two")


def test_eight_factorial_cells_and_independent_sweeps(case):
    arms = {
        arm.name: arm
        for arm in build_arms(
            case, ("factorial", "sweeps"), [10, 20, 40], [0.25, 0.5, 0.75]
        )
    }
    assert len(arms) == 36
    for cell in CELLS:
        scope, dense, fixed = cell
        settings = arms[factorial_name(cell)].settings
        assert settings.sources == (None if scope else ("asvs",))
        assert settings.mode is (SearchMode.SIMILARITY if dense else SearchMode.MMR)
        assert settings.depth == (5 if fixed else 7)
        assert (settings.candidate_depth, settings.diversity) == (20, 0.5)
    assert [arms[f"depth/similarity/{k}"].settings.depth for k in range(3, 9)] == list(
        range(3, 9)
    )
    base = arms["depth/mmr/5"].settings
    assert arms["candidates/mmr/10"].settings == replace(base, candidate_depth=10)
    assert arms["diversity/mmr/0.75"].settings == replace(base, diversity=0.75)
    assert arms["scope/mmr/both-filtered"].settings == replace(
        base, sources=("asvs", "cheatsheets")
    )
    assert arms["scope/mmr/unrestricted"].settings == base


def test_partition_of_source_candidate_and_rank_misses(case):
    settings = Treatment(("asvs",), SearchMode.MMR, 5)
    final = [hit("a"), hit("same-a"), hit("noise")]
    candidates = [*final, hit("c")]
    row = score(case, settings, final, candidates, lambda text: len(text.split()))
    assert row["source_excluded"] == ["control-b"]
    assert row["candidate_selection_misses"] == ["control-d"]
    assert row["final_ranking_misses"] == ["control-c"]
    assert row["final_ranking_stage"] == "native_mmr"
    assert row["metrics"]["evidence_recall"] == 1 / 4
    assert row["metrics"]["source_eligible_recall"] == 3 / 4
    assert row["metrics"]["candidate_recall"] == 2 / 4
    assert row["metrics"]["candidate_recall_of_eligible"] == 2 / 3
    assert row["metrics"]["evidence_redundancy"] == 1 / 2
    assert row["metrics"]["context_tokens"] == 6
    assert row["metrics"]["precision_at_5"] == 2 / 5

    unverified = score(case, settings, final[::-1], candidates, len)
    assert unverified["stage_attribution"] == "probe_mismatch"
    assert "candidate_selection_misses" not in unverified
    assert unverified["metrics"]["candidate_recall"] == 2 / 4
    assert unverified["metrics"]["evidence_recall"] == 1 / 4


def test_dense_cutoff_and_empty_rankings(case):
    settings = Treatment(("asvs",), SearchMode.SIMILARITY, 5)
    row = score(case, settings, [hit("a")], [hit("a"), hit("c")], len)
    assert row["final_ranking_stage"] == "dense_cutoff"
    assert row["final_ranking_misses"] == ["control-c"]
    empty = score(case, settings, [], [], len)
    assert empty["metrics"]["evidence_recall"] == 0
    assert empty["metrics"]["evidence_redundancy"] is None
    assert empty["metrics"]["context_tokens"] == 0
    failed = score(case, settings, None, [], len)
    assert "evidence_recall" not in failed["metrics"]


def test_direct_queries_freeze_native_mmr_parameters_and_probe_depth():
    calls = []

    def query_points(collection, **request):
        calls.append(request)
        points = (
            []
            if not request["with_payload"]
            else [
                SimpleNamespace(
                    id="a",
                    score=0.9,
                    payload={
                        "page_content": "fixture",
                        "metadata": {"source": "asvs", "chunk_id": "a"},
                    },
                )
            ]
        )
        return SimpleNamespace(points=points)

    search = LocalSearch(SimpleNamespace(query_points=query_points))
    vector = [0.25, 0.75]
    settings = Treatment(
        ("asvs",), SearchMode.MMR, 5, candidate_depth=10, diversity=0.75
    )
    assert search(vector, settings, candidate=False) == [
        Hit("a", 0.9, "asvs", "fixture")
    ]
    assert search(vector, settings, candidate=True) == []
    search(vector, Treatment(None, SearchMode.SIMILARITY, 5), candidate=False)
    first, probe, dense = calls
    assert (first["limit"], probe["limit"], dense["limit"]) == (5, 10, 5)
    assert first["query"] == probe["query"]
    assert first["query"].nearest == vector
    assert first["query"].mmr.diversity == 0.75
    assert first["query"].mmr.candidates_limit == 10
    assert first["query_filter"] == probe["query_filter"]
    assert first["query_filter"].must[0].match.any == ["asvs"]
    assert dense["query_filter"] is None and dense["query"] == vector
    assert all(record["with_vectors"] is False for record in calls)


def test_all_seven_factorial_contrasts_have_expected_units():
    rows = []
    for cell in CELLS:
        x, y, z = cell
        value = (
            1
            + 2 * x
            + 3 * y
            + 4 * z
            + 5 * x * y
            + 6 * x * z
            + 7 * y * z
            + 8 * x * y * z
        )
        rows.append(
            {
                "query_id": "q",
                "arm": factorial_name(cell),
                "repetition": 0,
                "creator": True,
                "factors": cell,
                "metrics": {"value": value},
            }
        )
    estimates = {
        row["effect"]: row["metrics"]["value"] for row in interaction_rows(rows)
    }
    a, b, c = FACTORS
    assert estimates == {
        a: 9.5,
        b: 11,
        c: 12.5,
        f"{a} × {b}": 9,
        f"{a} × {c}": 10,
        f"{b} × {c}": 11,
        f"{a} × {b} × {c}": 8,
    }
    rows[0]["metrics"] = {}
    assert all(row["metrics"] == {} for row in interaction_rows(rows))


def test_seeded_pairing_reuses_probes_and_keeps_failures_separate(case):
    other = replace(case, id="Q2")
    cases = [case, other]
    saved = {}

    def search(vector, treatment, *, candidate):
        saved.setdefault(tuple(vector), []).append(candidate)
        if vector == [2] and not candidate and treatment.sources is not None:
            raise ApiException("fixture failure")
        return [hit("a"), hit("c")] if candidate else [hit("a")]

    arms = {q.id: build_arms(q, ("factorial",), [], []) for q in cases}
    assert list(balanced_jobs(cases, arms, 8, 1)) == list(
        balanced_jobs(cases, arms, 8, 1)
    )
    rows = execute(
        cases,
        {"Q1": [1], "Q2": [2]},
        search,
        len,
        suites=("factorial",),
        candidate_depths=[],
        diversities=[],
        seed=8,
        repeats=2,
    )
    assert saved[(1,)][:8] == [False] * 8
    assert saved[(1,)].count(True) == 8
    scores = summarize(rows)["subsets"]
    assert scores["all"]["arms"]["factorial/000"]["trials"] == 4
    assert (
        scores["creator"]["arms"]["factorial/000"]["metrics"]["evidence_recall"]["n"]
        == 1
    )
    assert scores["non_creator"]["arms"]["factorial/000"]["retrieval_failures"] == 2
    assert (
        "evidence_recall"
        not in scores["non_creator"]["arms"]["factorial/000"]["metrics"]
    )
    assert scores["all"]["paired_differences"]["factorial/111"]["metrics"][
        "candidate_recall"
    ] == {"n": 2, "mean": 0.0}
    assert (
        scores["all"]["paired_differences"]["factorial/111"]["metrics"][
            "evidence_recall"
        ]["n"]
        == 1
    )


def test_current_and_historical_parity_are_reported_separately(case):
    current = replace(case, replay_ids=("older-id",))
    rows = [
        {
            "query_id": current.id,
            "arm": "factorial/000",
            "repetition": 0,
            "final": [{"id": "a"}],
        },
        {
            "query_id": current.id,
            "arm": "factorial/111",
            "repetition": 0,
            "final": [{"id": "b"}],
        },
    ]

    def search(plan, question):
        assert question == current.question
        return [SimpleNamespace(metadata={"chunk_id": "a" if plan.top_k == 7 else "b"})]

    checks = verify_parity([current], rows, search)[current.id]
    assert checks["original_matches_production"] and checks["all_off_matches_static"]
    assert not checks["original_matches_archived"]


@pytest.mark.parametrize("seed", (20261130, 20261137))
def test_frozen_historical_plans_have_five_creators_and_reject_drift(seed):
    replay, _ = load_input(REPLAY)
    checkpoint = read_results(CHECKPOINT)
    questions = load_dataset()
    rows = frozen_rows(replay, checkpoint, questions, seed)
    assert len(rows) == 25
    assert sum(row["id"] == row["creator"] for row in rows) == 5
    rows[-1]["creator"] = "changed"
    with pytest.raises(ValueError, match="Frozen creator"):
        frozen_rows(replay, checkpoint, questions, seed)
