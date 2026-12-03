"""Group frozen development questions before assigning evaluation folds."""

import random
from collections import defaultdict

from eval.evidence_schema import Dataset
from eval.static_retrieval.common import SEED


def groups(dataset: Dataset, inherited: dict[str, list[str]]) -> dict[str, str]:
    """Keep common families, topics, positive source spans and inherited references together."""
    parent = {qid: qid for qid in dataset.queries}

    def root(qid: str) -> str:
        while parent[qid] != qid:
            qid = parent[qid]
        return qid

    def join(left: str, right: str) -> None:
        a, b = sorted((root(left), root(right)))
        parent[b] = a

    owners: dict[tuple[str, str], str] = {}
    intervals = defaultdict(list)
    units = dataset.clause_units()
    for qid, query in sorted(dataset.queries.items()):
        keys = [("family", query.family)]
        if topic := query.attributes.get("topic"):
            keys.append(("topic", str(topic)))
        keys.extend(("inherited", ref) for ref in inherited.get(qid, []))
        for key in keys:
            join(qid, owners.setdefault(key, qid))
        clauses = {
            clause
            for group in query.groups.values()
            for option in group.alternatives
            for clause in option.content | option.conditions
        }
        for clause in sorted(clauses):
            unit = units[clause]
            span = unit.clauses[clause]
            key = unit.document.source, unit.document.revision, unit.document.path
            for previous, start, end in intervals[key]:
                if previous != qid and max(start, span.start) < min(end, span.end):
                    join(qid, previous)
            intervals[key].append((qid, span.start, span.end))
    return {qid: root(qid) for qid in sorted(parent)}


def assignment(
    group_map: dict[str, str], count: int, seed: int = SEED
) -> list[list[str]]:
    by_group = defaultdict(list)
    for qid, group_id in sorted(group_map.items()):
        by_group[group_id].append(qid)
    if not 2 <= count <= len(by_group):
        raise ValueError("Expected at least one independent component per fold.")
    components = list(by_group.values())
    random.Random(seed).shuffle(components)
    components.sort(key=len, reverse=True)
    folds: list[list[str]] = [[] for _ in range(count)]
    for component in components:
        min(folds, key=len).extend(component)
    return [sorted(fold) for fold in folds]
