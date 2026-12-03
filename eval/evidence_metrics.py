from collections import Counter, defaultdict
from math import log2
from typing import Literal, TypedDict

from eval.evidence_mapping import RankedChunk
from eval.evidence_schema import Clause, Query

Judgment = Literal["relevant", "irrelevant", "unjudged"]
GRADE = {"required": 3, "supporting": 2, "optional": 1}


class Evaluation(TypedDict):
    metrics: dict[str, float | int | None]
    judgments: dict[str, int]
    ranks: list[Judgment]
    completed: list[str]
    complete_clauses: list[str]
    completeness: dict


def add_interval(intervals: list[tuple[int, int]], start: int, end: int) -> bool:
    """Merge mapped fragments. Return whether they add any source text."""
    if any(left <= start and end <= right for left, right in intervals):
        return False
    intervals.append((start, end))
    merged: list[tuple[int, int]] = []
    for left, right in sorted(intervals):
        if merged and left <= merged[-1][1]:
            prev, old_right = merged[-1]
            merged[-1] = prev, max(right, old_right)
        else:
            merged.append((left, right))
    intervals[:] = merged
    return True


def is_irrelevant(chunk: RankedChunk, query: Query) -> bool:
    if chunk.id in query.irrelevant_chunks:
        return True
    if chunk.span is None:
        return False
    covered = []
    for piece in chunk.fragments:
        if piece.clause in query.irrelevant_clauses:
            add_interval(covered, piece.start, piece.end)
    return covered == [(chunk.span.start, chunk.span.end)]


def evaluate(
    query: Query,
    clauses: dict[str, Clause],
    ranked: list[RankedChunk],
    k: int,
) -> Evaluation:
    if k < 1:
        raise ValueError("Cutoff must be positive.")
    positive_groups = defaultdict(set)
    for group_id, group in query.groups.items():
        for alt in group.alternatives:
            for clause_id in alt.content | alt.conditions:
                positive_groups[clause_id].add(group_id)

    spans = defaultdict(list)
    complete_clauses: set[str] = set()
    completed_at: dict[str, int] = {}
    judgments: list[Judgment] = []
    redundant = 0
    prefix = ranked[:k]
    gains = []
    for rank, chunk in enumerate(prefix, 1):
        labels = {piece.clause for piece in chunk.fragments}
        if labels & positive_groups.keys():
            judgments.append("relevant")
        elif is_irrelevant(chunk, query):
            judgments.append("irrelevant")
        else:
            judgments.append("unjudged")

        novel = False
        for piece in chunk.fragments:
            owners = positive_groups.get(piece.clause)
            if not owners:
                continue
            covered = spans[piece.clause]
            if add_interval(covered, piece.start, piece.end):
                novel |= bool(owners - completed_at.keys())
            clause = clauses[piece.clause]
            if covered[0] == (clause.start, clause.end):
                complete_clauses.add(piece.clause)
        if judgments[-1] == "relevant" and not novel:
            redundant += 1

        new = {
            group_id
            for group_id, group in query.groups.items()
            if group_id not in completed_at
            and any(
                (alt.content | alt.conditions) <= complete_clauses
                for alt in group.alternatives
            )
        }
        completed_at.update(dict.fromkeys(new, rank))
        gains.append(
            max((GRADE[query.groups[group_id].role] for group_id in new), default=0)
        )

    required = {
        group_id for group_id, group in query.groups.items() if group.role == "required"
    }
    covered_aspects = sum(
        groups <= completed_at.keys() for groups in query.aspects.values()
    )
    conditional = {
        group_id: [
            option
            for option in query.groups[group_id].alternatives
            if option.conditions and option.content <= complete_clauses
        ]
        for group_id in required
    }
    eligible = sorted(group_id for group_id, options in conditional.items() if options)
    satisfied = sorted(
        group_id
        for group_id in eligible
        if any(
            option.conditions <= complete_clauses for option in conditional[group_id]
        )
    )
    mandatory = query.required_conditions or {}
    covered = sorted(
        name for name, witnesses in mandatory.items() if witnesses & complete_clauses
    )
    ideal = sorted(
        (GRADE[group.role] for group in query.groups.values()), reverse=True
    )[:k]

    def dcg(grades: list[int]) -> float:
        return sum(
            (2**grade - 1) / log2(rank + 1) for rank, grade in enumerate(grades, 1)
        )

    counts = Counter(judgments)
    relevant, irrelevant = counts["relevant"], counts["irrelevant"]
    return {
        "metrics": {
            "evidence_recall": len(required & completed_at.keys()) / len(required),
            "precision": relevant / k,
            "ndcg": dcg(gains) / dcg(ideal),
            "mrr": 1 / min(completed_at.values()) if completed_at else 0.0,
            "aspect_coverage": covered_aspects / len(query.aspects)
            if query.aspects
            else None,
            "required_condition_coverage": len(covered) / len(mandatory)
            if mandatory
            else None,
            "primary_evidence_conditioned_completeness": len(satisfied) / len(eligible)
            if eligible
            else None,
            "evidence_redundancy": redundant / relevant if relevant else None,
            "context_tokens": sum(chunk.tokens for chunk in prefix),
            "judgment_coverage": (relevant + irrelevant) / len(prefix)
            if prefix
            else None,
        },
        "judgments": {
            label: counts[label] for label in ("relevant", "irrelevant", "unjudged")
        },
        "ranks": judgments,
        "completed": sorted(completed_at),
        "complete_clauses": sorted(complete_clauses),
        "completeness": {
            "required_condition_coverage": {
                "annotated": query.required_conditions is not None,
                "numerator": len(covered),
                "denominator": len(mandatory),
                "covered": covered,
                "missing": sorted(mandatory.keys() - set(covered)),
            },
            "primary_evidence_conditioned_completeness": {
                "numerator": len(satisfied),
                "denominator": len(eligible),
                "covered_groups": satisfied,
                "eligible_groups": eligible,
            },
        },
    }


def evaluate_legacy(
    query: Query, clauses: dict[str, Clause], ranked: list[RankedChunk], k: int
) -> dict:
    """Reproduce the historical pilot result format and condition denominator."""
    result = evaluate(query, clauses, ranked, k)
    complete_clauses = set(result["complete_clauses"])
    eligible = {
        name
        for name, group in query.groups.items()
        if group.role == "required"
        and any(alt.conditions for alt in group.alternatives)
        and any(alt.content <= complete_clauses for alt in group.alternatives)
    }
    metrics = result["metrics"].copy()
    del metrics["required_condition_coverage"]
    del metrics["primary_evidence_conditioned_completeness"]
    metrics["conditional_completeness"] = (
        len(eligible.intersection(result["completed"])) / len(eligible)
        if eligible
        else None
    )
    return {
        **{key: value for key, value in result.items() if key != "completeness"},
        "metrics": metrics,
    }
