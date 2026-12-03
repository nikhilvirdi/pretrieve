"""Display blinded answers, gold obligations and selected passages for local review."""

import argparse
from pathlib import Path

from eval.rag_reliability.retrieval import OUTPUT
from eval.static_retrieval.common import read_checkpoint


def show(path: Path, queries: list[str], cases: list[str], cited_text: bool) -> None:
    packet = read_checkpoint(path)
    selected = set(queries) | {packet[case]["qid"] for case in cases}
    for qid in sorted(selected):
        entries = {key: row for key, row in packet.items() if row["qid"] == qid}
        first = next(iter(entries.values()))
        print(qid, first["question"])
        for name, options in first["obligations"]["required_groups"].items():
            print(
                "GROUP",
                name,
                [
                    " ".join(piece["text"].split())
                    for option in options
                    for piece in option["content"] + option["conditions"]
                ],
            )
        for name, options in first["obligations"]["mandatory_conditions"].items():
            print(
                "CONDITION",
                name,
                [" ".join(piece["text"].split()) for piece in options],
            )
        for key, row in entries.items():
            if cases and key not in cases and qid not in queries:
                continue
            print(key, row["status"], f"{len(row['claims'])} claims")
            cites = {name for claim in row["claims"] for name in claim["citations"]}
            for i, claim in enumerate(row["claims"], 1):
                print(i, ",".join(claim["citations"]), " ".join(claim["text"].split()))
            for name, source in row["sources"].items():
                if name in cites:
                    print("CITED", name, source["source"], source["heading"])
                    if cited_text:
                        print(" ".join(source["text"].split()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--packet", type=Path, default=OUTPUT / "f-claims" / "blind.json.gz"
    )
    parser.add_argument("--queries", nargs="*", default=[])
    parser.add_argument("--cases", nargs="*", default=[])
    parser.add_argument("--cited-text", action="store_true")
    args = parser.parse_args()
    show(args.packet, args.queries, args.cases, args.cited_text)
