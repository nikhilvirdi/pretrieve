"""Paired factorial contrasts on development source, mode, and endpoint depth."""

from itertools import product

from eval.static_retrieval.common import RESULTS, checkpoint, read_checkpoint
from eval.static_retrieval.score import PRIMARY, paired


def contrasts(rows: list[dict]) -> dict:
    indexed = {
        (row["query"], row["arm"]): row for row in rows if row["failure"] is None
    }
    queries = sorted({query for query, _ in indexed})
    results = {}
    for restricted in ("asvs", "cheatsheets"):
        factors = ("restricted", "mmr", "k8")
        cells = {
            flags: f"{restricted if scope else 'all'}/{'mmr' if mode else 'similarity'}/k{8 if depth else 3}"
            for flags in product((0, 1), repeat=3)
            for scope, mode, depth in (flags,)
        }
        group = {}
        for effect in product((0, 1), repeat=3):
            size = sum(effect)
            if size == 0:
                continue
            label = " x ".join(
                name for name, include in zip(factors, effect, strict=True) if include
            )
            group[label] = {}
            for metric in PRIMARY:
                deltas = {}
                for query in queries:
                    observations = {
                        flags: indexed.get((query, arm), {})
                        .get("metrics", {})
                        .get(metric)
                        for flags, arm in cells.items()
                    }
                    if any(value is None for value in observations.values()):
                        continue
                    deltas[query] = sum(
                        (-1)
                        ** (
                            size
                            - sum(
                                bit * include
                                for bit, include in zip(flags, effect, strict=True)
                            )
                        )
                        * value
                        for flags, value in observations.items()
                    ) / 2 ** (3 - size)
                group[label][metric] = {
                    **paired(list(deltas.values())),
                    "per_query": deltas,
                }
        results[restricted] = group
    return results


if __name__ == "__main__":
    directory = RESULTS / "a-dev"
    rows = read_checkpoint(directory / "scores-v1.json.gz")
    checkpoint(directory / "factorial-contrasts-v1.json", contrasts(rows))
