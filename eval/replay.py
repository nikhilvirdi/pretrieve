import argparse
from pathlib import Path

from app.config import Settings
from app.models.plan import Plan
from app.retriever.retriever import execute_plan
from eval.metrics import retrieval_scores
from eval.report import read_results
from eval.run_eval import atomic_json, build_schedule, integrity, load_dataset


def replay(checkpoint, questions, seeds):
    fresh = {
        row["job"]["id"]: row
        for row in checkpoint["rows"]
        if row["job"]["system"] == "dynamic"
        and row["job"]["phase"] == "cold"
        and row["job"]["rep"] == 0
        and row["plan"] is not None
    }
    if set(fresh) != {item.id for item in questions}:
        raise ValueError("Replay requires a recorded fresh plan for every query.")
    by_id = {item.id: item for item in questions}
    orders = []
    for seed in seeds:
        plans = {}
        rows = []
        for job in build_schedule(questions, ["pretrieve"], seed, 1, "cold"):
            question = by_id[job["id"]]
            label = fresh[question.id]["classified"]
            first = plans.setdefault(label, fresh[question.id])
            plan = Plan.model_validate(first["plan"])
            chunks = [
                doc.metadata["chunk_id"]
                for doc in execute_plan(plan, question.question)
            ]
            relevant = [str(value) for value in question.relevant_chunks]
            rows.append(
                {
                    "id": question.id,
                    "classified": label,
                    "creator": first["job"]["id"],
                    "plan": first["plan"],
                    "chunks": chunks,
                    "at_5": retrieval_scores(chunks, relevant, 5),
                }
            )
        orders.append({"seed": seed, "rows": rows})
    return {
        "kind": "retrieval_only_plan_replay",
        "source_run": checkpoint["run_id"],
        "dataset_sha256": checkpoint["config"]["dataset_sha256"],
        "fingerprint": checkpoint["config"]["fingerprint"],
        "orders": orders,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay retrieval with recorded first-query plans."
    )
    parser.add_argument("primary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path.")
    checkpoint = read_results(args.primary)
    questions = load_dataset()
    integrity(Settings(), questions)
    original = checkpoint["config"]["seed"]
    if args.seed == original:
        parser.error("Choose a different order.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, replay(checkpoint, questions, [original, args.seed]))


if __name__ == "__main__":
    main()
