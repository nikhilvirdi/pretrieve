"""Apply explicitly scoped negative judgments and display the remaining blind review queue."""

import argparse
from pathlib import Path

from eval.run_evidence import content_fingerprint
from eval.static_retrieval.common import checkpoint, development, read_checkpoint

# These prompts explicitly ask what a named document, example, glossary, or ASVS provision says.
DOCUMENT_QUESTIONS = frozenset(
    "D05 D06 D12 D15 D16 D19 D20 D21 D24 D26 D27 D28 D29 D30 D35 D36 D37 D40 D43 D44 D49".split()
)


def outside_scope(query_id: str, source: dict, dev) -> str | None:
    query = dev.dataset.queries[query_id]
    if all(
        group.authority_sources is not None
        and source["source"] not in group.authority_sources
        for group in query.groups.values()
    ):
        return "Source lacks authority for every requested evidence group under the frozen question specification."
    if query_id not in DOCUMENT_QUESTIONS:
        return None
    units = dev.dataset.clause_units()
    refs = {
        (units[clause].document.source, units[clause].document.path)
        for group in query.groups.values()
        for option in group.alternatives
        for clause in option.content | option.conditions
    }
    if len(refs) == 1 and (source["source"], source["path"]) not in refs:
        return "The prompt asks what a specific named source, example, glossary, or ASVS provision says. This passage is from another document."
    return None


def scope_review(directory: Path) -> None:
    queue = read_checkpoint(directory / "blind-queue.json.gz")
    dev = development()
    decisions = [
        {"id": row["review_id"], "label": "irrelevant", "reason": reason}
        for row in queue
        if (reason := outside_scope(row["query"], row["source"], dev))
    ]
    checkpoint(
        directory / "review" / "01-scope-v1.json",
        {
            "queue_sha256": content_fingerprint(queue),
            "reviewer": "document and grouped source authority rule",
            "document_specific_queries": sorted(DOCUMENT_QUESTIONS),
            "decisions": decisions,
        },
    )
    print(
        f"{len(decisions)} source-scoped negatives; {len(queue) - len(decisions)} passages remain."
    )


def show(directory: Path, first: int, last: int, excerpt: int) -> None:
    reviewed = {
        item["id"]
        for path in (directory / "review").glob("*.json")
        for item in read_checkpoint(path)["decisions"]
    }
    grouped = {}
    for row in read_checkpoint(directory / "blind-queue.json.gz"):
        if first <= int(row["query"][1:]) <= last and row["review_id"] not in reviewed:
            grouped.setdefault(row["query"], []).append(row)
    for query_id, rows in sorted(grouped.items()):
        print(query_id, rows[0]["question"])
        for row in rows:
            path = (
                row["source"]["path"]
                .split("/")[-1]
                .replace("_Cheat_Sheet.md", "")
                .replace(".md", "")
            )
            body = " ".join(row["text"].split())
            print(f"{row['review_id']} {path} | {row['heading']} | {body[:excerpt]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--questions", nargs=2, type=int)
    parser.add_argument("--excerpt", type=int, default=140)
    args = parser.parse_args()
    if args.questions:
        show(args.directory, *args.questions, args.excerpt)
    else:
        scope_review(args.directory)
