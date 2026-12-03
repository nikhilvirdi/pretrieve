"""Score chunking effects at the same cutoffs and on the same queries."""

import argparse
from collections import defaultdict
from pathlib import Path

from eval.static_retrieval.chunk_experiment import CONTROL
from eval.static_retrieval.common import RESULTS, checkpoint, read_checkpoint
from eval.static_retrieval.score import PRIMARY, paired

CONTROLS = {
    "recursive-180-50": CONTROL,
    "recursive-180-25": "recursive-180-50",
    "structured": "recursive-180-25",
    "enriched": "structured",
    "enriched-parent": "enriched",
}


def comparisons(rows: list[dict]) -> dict:
    arms = defaultdict(dict)
    for row in rows:
        if row["failure"] is None:
            arms[row["arm"]][row["query"]] = row["metrics"]
    output = {}
    for arm, queries in sorted(arms.items()):
        strategy, limit = arm.split("/")
        if strategy == CONTROL:
            continue
        comparators = dict.fromkeys((CONTROL, CONTROLS[strategy]))
        output[arm] = {}
        for comparator in comparators:
            reference = f"{comparator}/{limit}"
            base = arms[reference]
            differences = {}
            stats = {}
            for metric in (*PRIMARY, "context_tokens"):
                deltas = {
                    qid: scores[metric] - base[qid][metric]
                    for qid, scores in queries.items()
                    if qid in base
                    and scores[metric] is not None
                    and base[qid][metric] is not None
                }
                differences[metric] = deltas
                stats[metric] = paired(list(deltas.values()))
            output[arm][reference] = {"paired": stats, "per_query": differences}
    return output


def control_parity(directory: Path, reference: Path) -> dict:
    results = {}
    for path in sorted((directory / "queries").glob("D*.json.gz")):
        chunking = read_checkpoint(path)
        ablation = read_checkpoint(reference / "queries" / path.name)
        result = [point_id for point_id, _ in chunking["arms"][CONTROL]["ranking"]]
        results[chunking["query_id"]] = {
            f"k{k}": result[:k]
            == [hit["id"] for hit in ablation["arms"][f"all/similarity/k{k}"]["final"]]
            for k in (5, 8)
        }
    if len(results) != 50:
        raise ValueError("Backend parity requires the same 50 observed queries.")
    return {
        "exact_order_matches": {
            key: sum(row[key] for row in results.values()) for key in ("k5", "k8")
        },
        "per_query": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "b-chunking")
    parser.add_argument("--native", type=Path, default=RESULTS / "a-dev")
    args = parser.parse_args()
    directory = args.input
    rows = read_checkpoint(directory / "scores-v1.json.gz")
    checkpoint(directory / "matched-comparisons-v1.json", comparisons(rows))
    checkpoint(
        directory / "native-dense-parity-v1.json",
        control_parity(directory, args.native),
    )
