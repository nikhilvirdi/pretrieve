"""Paired comparisons to the selected arm on the final judgment snapshot."""

import argparse
from collections import defaultdict
from pathlib import Path

from eval.static_retrieval.common import RESULTS, checkpoint, read_checkpoint
from eval.static_retrieval.score import PRIMARY, paired
from eval.static_retrieval.validate_baseline import SELECTED


def compare(rows: list[dict]) -> dict:
    arms = defaultdict(dict)
    for row in rows:
        if row["failure"] is None:
            arms[row["arm"]][row["query"]] = row
    baseline = arms[SELECTED]
    comparisons = {}
    for name, observations in sorted(arms.items()):
        if name == SELECTED:
            continue
        metrics = {}
        for metric in (*PRIMARY, "context_tokens"):
            differences = {}
            for qid, row in sorted(observations.items()):
                if qid not in baseline:
                    continue
                left, right = row["metrics"][metric], baseline[qid]["metrics"][metric]
                if left is not None and right is not None:
                    differences[qid] = left - right
            metrics[metric] = {
                **paired(list(differences.values())),
                "per_query": differences,
            }
        comparisons[name] = metrics
    return comparisons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "d-static")
    directory = parser.parse_args().input
    rows = read_checkpoint(directory / "scores-v1.json.gz")
    checkpoint(directory / "paired-vs-selected-v1.json", compare(rows))
