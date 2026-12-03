"""Compute grouped bootstrap uncertainty for the sufficiency operating points."""

from collections import defaultdict
from random import Random
from statistics import quantiles

from eval.rag_reliability.retrieval import OUTPUT
from eval.rag_reliability.sufficiency import measures
from eval.static_retrieval.common import SEED, checkpoint, read_checkpoint


def intervals(labels: dict, groups: dict[str, str], draws: int = 4096) -> dict:
    units = defaultdict(list)
    for qid, row in sorted(labels.items()):
        units[groups[qid]].append((row["insufficient"], row["flagged"]))
    components = list(units.values())
    distribution = {key: [] for key in ("precision", "recall", "fpr", "risk_unflagged")}
    rng = Random(SEED)
    for _ in range(draws):
        labels = [
            pair
            for component in rng.choices(components, k=len(components))
            for pair in component
        ]
        truth, prediction = map(list, zip(*labels, strict=True))
        if not any(truth) or all(truth):
            continue
        result = measures(truth, prediction)
        for key, values in distribution.items():
            if result[key] is not None:
                values.append(result[key])
    return {
        key: {"ci95": [cuts[0], cuts[-1]], "replicates": len(values)}
        for key, values in distribution.items()
        if len(values) >= 2 and (cuts := quantiles(values, n=40, method="inclusive"))
    }


if __name__ == "__main__":
    directory = OUTPUT / "b-sufficiency"
    groups = read_checkpoint(directory / "folds.json")["components"]
    rows = read_checkpoint(directory / "per-query.json.gz")
    checkpoint(
        directory / "grouped-intervals.json",
        {
            "method": "Grouped percentile bootstrap of fixed out-of-fold decisions; no threshold refitting. Descriptive uncertainty on the 50-query development set.",
            "signals": {
                metric: intervals(labels, groups) for metric, labels in rows.items()
            },
        },
    )
