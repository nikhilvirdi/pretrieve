"""Measure lexical candidate generation separately from native request timings."""

import argparse
from statistics import median
from time import perf_counter

from eval.final_evaluation.preflight import STATIC_CONFIG
from eval.final_evaluation.protocol import OUTPUT, load
from eval.final_evaluation.release import RELEASE, package
from eval.final_evaluation.retrieval_scores import inputs
from eval.static_retrieval.baseline import StaticRetriever
from eval.static_retrieval.common import checkpoint, offline, read_checkpoint


def run(*, isolated=False):
    offline()
    target = OUTPUT / (
        "candidate-cost-isolated.json" if isolated else "candidate-cost.json"
    )
    if target.exists():
        return
    _, key = load()
    records, _, manifest = inputs()
    holdout = package(key)
    order = read_checkpoint(RELEASE)["ordered_questions"]
    bm25 = StaticRetriever.open(config_path=STATIC_CONFIG)
    bm25.index.search("transport security", depth=20)
    result = {}
    for qid in order:
        row = records[f"{qid}-D"]
        if not row["retrieval_ok"]:
            continue
        query = holdout.dataset.queries[qid].question
        times = []
        for _ in range(7):
            start = perf_counter()
            ranking = bm25.index.search(query, depth=bm25.config.candidate_children)
            times.append((perf_counter() - start) * 1000)
            if [list(pair) for pair in ranking] != row["candidate_ranking"]:
                raise ValueError(f"Lexical candidate generation drift for {qid}.")
        result[qid] = {
            "candidate_count": len(ranking),
            "trials_ms": times,
            "median_ms": median(times),
        }
    checkpoint(
        target,
        {
            "protocol_sha256": key,
            "raw_sha256": manifest["native_sha256"],
            "scope": "Seven local BM25 child-ranking probes per matched archived query excluding parent packing, query routing and generation. Dense top-20 probe costs are saved in candidate-proxy/ and are not native Qdrant internal candidate-generation timings.",
            **(
                {
                    "sensitivity": "Same lexical probe after other evaluation jobs finished. The first probe overlapped with offline source mapping and remains preserved."
                }
                if isolated
                else {}
            ),
            "per_query": result,
            "median_per_query_median_ms": median(
                row["median_ms"] for row in result.values()
            )
            if result
            else None,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated", action="store_true")
    run(isolated=parser.parse_args().isolated)
