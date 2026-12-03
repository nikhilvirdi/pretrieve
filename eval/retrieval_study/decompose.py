"""Bounded source-preserving query emphasis and rank merging for the local study."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from statistics import mean

from eval.candidate_pool import words
from eval.static_retrieval.algorithms import reciprocal_rank_fusion
from eval.static_retrieval.index import Ranking

STRICT = re.compile(
    r"\?\s+(?=\w)|;\s+|,?\s+and\s+(?=(?:how|what|which|when|why|where|who|can|must|does|should|do)\b)",
    re.I,
)
EXTRA = re.compile(
    r"[,;]\s+(?:including|especially|with respect to)\s+|\s+(?:versus|vs\.?|compared (?:with|to))\s+|[,;]\s+and\s+",
    re.I,
)
DEPENDENT = re.compile(r"^(?:if|unless|except|otherwise|only if|when)\b", re.I)


@dataclass(frozen=True)
class Split:
    left: str
    right: str
    boundary: str


def splits(question: str, separators: re.Pattern) -> list[Split]:
    options = []
    for match in separators.finditer(question):
        left, right = (
            question[: match.start()].strip(" ,;?"),
            question[match.end() :].strip(" ,;?"),
        )
        if min(len(words(left)), len(words(right))) >= 4 and not DEPENDENT.match(right):
            options.append(Split(left, right, match[0].strip()))
    return options


def fixed(question: str) -> Split | None:
    return next(iter(splits(question, STRICT)), None)


def dynamic(question: str, idf: Mapping[str, float]) -> Split | None:
    options = splits(question, STRICT) + splits(question, EXTRA)

    def distinctiveness(pair: Split) -> float:
        left, right = set(words(pair.left)), set(words(pair.right))
        return min(
            mean(idf.get(term, 0.0) for term in part) if part else 0.0
            for part in (left - right, right - left)
        )

    return max(options, key=distinctiveness, default=None)


def emphasized(question: str, focus: str) -> str:
    """Keep the entire original question, then repeat the selected facet once."""
    return f"{question} {focus}" if focus else question


def interleave(lists: list[Ranking]) -> Ranking:
    ranked = {}
    for rank in range(max((len(branch) for branch in lists), default=0)):
        for branch in lists:
            if rank < len(branch):
                point_id, score = branch[rank]
                ranked.setdefault(point_id, score)
    return list(ranked.items())


def merge(lists: list[Ranking], mode: str) -> Ranking:
    if len(lists) == 1:
        return lists[0]
    if mode == "rrf":
        return reciprocal_rank_fusion(*lists)
    if mode == "interleave":
        return interleave(lists)
    raise ValueError("Unsupported merge policy.")
