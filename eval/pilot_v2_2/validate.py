"""Verify the reviewed pilot export and replay its frozen rankings."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from math import isclose
from pathlib import Path

from eval.dataset_tools import canonical_model, group_clauses, validate_equivalence
from eval.evidence_mapping import (
    RankedChunk,
    canonical_source,
    digest,
    pinned_reader,
    verify_mapping,
)
from eval.evidence_metrics import evaluate, evaluate_legacy
from eval.evidence_schema import ChunkManifest, Dataset, DocumentRef
from eval.pilot_v2_1.pool import METHODS
from eval.run_evidence import latency_summary, load_input, summarize_scores

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "pilot_v2_1"
FILES = (
    "dataset_reviewed",
    "mappings_reviewed",
    "judgments_reviewed_export",
    "judgments_audit_log",
    "audit_results",
    "pilot_v2_2_export",
)

# Controls, recommendations, and limitations that answer the question directly.
CONTENT = {
    "P02": ("P02-eu1.c3",),
    "P03": ("P03-eu2.c2", "P03-eu3.c2", "P03-eu3.c3"),
    "P04": ("P04-eu1.c2", "P04-eu2.c2"),
    "P05": ("P05-eu1.c2", "P05-eu2.c2", "P05-eu3.c2", "P05-eu3.c3"),
    "P06": ("P06-alt-decoding.c1", "P06-eu2.c1", "P06-eu3a.c2", "P06-eu3b.c1"),
    "P08": ("P08-eu1.c3", "P08-alt-sql.c3", "P08-alt-sql-manual.c3"),
    "P09": ("P09-eu3.argon2i-t1", "P09-eu3.argon2i-t2"),
    "P10": ("P10-eu1c.c2", "P10-eu2.c1", "P10-eu2.c2", "P10-eu3.c2"),
}

# Narrow witnesses anchored inside previously verified clauses.
SUBSPANS = {
    "P04-l1-l2": ("P04-eu1.c1", "for L1 and L2 applications"),
    "P04-l3": ("P04-eu1.c2", "for L3 applications"),
    "P04-second-valid-request": (
        "P04-eu2.c1",
        "For the second valid request with an authorization code that has already been used to issue an access token",
    ),
    "P05-read-only-scope": (
        "P05-eu1.c2",
        "If read-only disclosure of the store is in your threat model",
    ),
    "P08-sql-values": ("P08-eu1.c3", "For SQL values"),
    "P08-sql-dynamic-data": (
        "P08-alt-sql.c3",
        "when including dynamic data in SQL requests",
    ),
    "P08-sql-untrusted-values": (
        "P08-alt-sql-manual.c3",
        "untrusted values to construct SQL queries",
    ),
    "P10-mixed-algorithms": (
        "P10-eu2.c2",
        "If both symmetric and asymmetric must be supported",
    ),
    "P10-reused-private-key": (
        "P10-eu3.c1",
        "if a token issuer uses the same private key for issuing tokens to different audiences",
    ),
    "P10-dynamic-audience": (
        "P10-eu3.c2",
        "If the audience identifier is dynamically provisioned",
    ),
}

REQUIRED = {
    "P01": {
        "validated-number": ["P01-eu1.c1"],
        "stronger-methods-offered": ["P01-eu1.c2"],
        "risk-disclosure": ["P01-eu1.c3"],
        "level-three-prohibition": ["P01-eu1.c4"],
    },
    "P02": {"non-preflight-scope": ["P02-eu1.c1"]},
    "P03": {},
    "P04": {
        "level-one-and-two": ["P04-l1-l2"],
        "level-three": ["P04-l3"],
        "authorization-response": ["P04-eu2.c0"],
        "second-valid-token-request": ["P04-second-valid-request"],
    },
    "P05": {"read-only-disclosure": ["P05-read-only-scope"]},
    "P06": {
        "accepted-file-or-archive": ["P06-eu1.c1"],
        "level-one-file-scope": ["P06-eu1.c3"],
        "level-two-and-higher-file-scope": ["P06-eu1.c4"],
    },
    "P07": {},
    "P08": {
        "sql-value-scope": [
            "P08-sql-values",
            "P08-sql-dynamic-data",
            "P08-sql-untrusted-values",
        ]
    },
    "P09": {},
    "P10": {
        "mixed-key-types": ["P10-mixed-algorithms"],
        "private-key-reuse": ["P10-reused-private-key"],
        "dynamic-audience": ["P10-dynamic-audience"],
    },
}

ASVS_GROUPS = frozenset(
    {
        "P01-E1",
        "P02-E1",
        "P04-E1",
        "P04-E2",
        "P06-E1",
        "P07-E1",
        "P09-E1",
        "P09-E2",
        "P10-E4",
        "P10-E5",
    }
)


def need(matches, description):
    if not matches:
        raise ValueError(description)


def read(path):
    return load_input(path)[0]


def verify_export(old, reviewed, compact, judgments, audit_log, baseline, mappings):
    need(
        compact["sources"] == reviewed["sources"] == old["sources"],
        "Source pins changed.",
    )
    need(
        set(old["queries"])
        == set(reviewed["queries"])
        == set(judgments)
        == set(audit_log),
        "Query inventory differs.",
    )
    evidence = old["evidence"].copy()
    for eid in compact["removed_units"]:
        del evidence[eid]
    evidence.update(compact["added_or_updated_units"])
    need(evidence == reviewed["evidence"], "Compact evidence delta differs.")
    all_ids = set()
    flags = {
        (qid, cid): values
        for qid, rows in compact["wrong_branch_conditions"].items()
        for cid, values in rows.items()
    }
    contingency = Counter()
    prior_judged = Counter()
    supplied_judged = Counter()
    for qid, query in reviewed["queries"].items():
        original = old["queries"][qid]
        need(
            all(
                query[key] == original[key]
                for key in ("question", "family", "split", "aspects")
            ),
            f"Query identity changed: {qid}",
        )
        groups = original["groups"].copy()
        for gid in compact["removed_groups"].get(qid, []):
            del groups[gid]
        groups.update(compact["added_or_updated_groups"].get(qid, {}))
        need(groups == query["groups"], f"Compact groups differ: {qid}")
        old_rows = baseline[qid]
        rows = judgments[qid]
        audits = audit_log[qid]
        need(
            rows.keys() == audits.keys() == old_rows.keys(),
            f"Candidate pool differs: {qid}",
        )
        all_ids.update(rows)
        need(
            set(query["irrelevant_chunks"])
            == set(compact["irrelevant_chunks"][qid])
            == {cid for cid, row in rows.items() if row["judgment"] == "irrelevant"},
            f"Explicit negatives differ: {qid}",
        )
        need(
            compact["relevant_chunks"][qid]
            == {
                cid: row["reviewed_clauses"]
                for cid, row in rows.items()
                if row["judgment"] == "relevant"
            },
            f"Compact positives differ: {qid}",
        )
        for cid, row in rows.items():
            prior, audit = old_rows[cid], audits[cid]
            need(
                row["tokens"] == prior["tokens"]
                and row["supplied"] == prior["supplied"]
                and row["supplied_tokens_match"] == prior["supplied_tokens_match"],
                f"Candidate provenance changed: {qid}/{cid}",
            )
            need(
                bool(audit["reason"].strip())
                and row["judgment"] in {"relevant", "irrelevant"}
                and row["judgment"] == audit["reviewed_judgment"]
                and row["reviewed_clauses"] == audit["reviewed_clauses"]
                and prior["judgment"] == audit["baseline_judgment"]
                and prior["reviewed_clauses"] == audit["baseline_clauses"]
                and row["wrong_branch_conditions"]
                == audit["wrong_branch_conditions"]
                == flags.get((qid, cid), []),
                f"Judgment audit differs: {qid}/{cid}",
            )
            if row["wrong_branch_conditions"]:
                need(
                    row["judgment"] == "irrelevant",
                    f"Wrong-branch evidence credited: {qid}/{cid}",
                )
            edge = f"{prior['judgment']}->{row['judgment']}"
            contingency[edge] += 1
            if prior["judgment"] != "unjudged":
                expected = compact["baseline_judged_60"][qid][cid]
                need(
                    expected
                    == {
                        k: audit[k]
                        for k in (
                            "baseline_judgment",
                            "baseline_clauses",
                            "reviewed_judgment",
                            "reviewed_clauses",
                        )
                    },
                    f"Compact prior-judged record differs: {qid}/{cid}",
                )
                prior_judged[edge] += 1
            if prior["supplied"] is not None:
                supplied_label = "relevant" if audit["supplied_grade"] else "irrelevant"
                supplied_judged[f"{supplied_label}->{row['judgment']}"] += 1
    need(
        sum(contingency.values()) == 283
        and len(all_ids) == 264
        and all_ids == set(mappings["chunks"]),
        "Expected 283 judged pairs over 264 mapped chunks.",
    )
    return dict(contingency), dict(prior_judged), dict(supplied_judged)


def revise_annotations(dataset, mappings, read_source):
    units = {
        cid: unit for unit in dataset["evidence"].values() for cid in unit["clauses"]
    }
    for qid, names in CONTENT.items():
        for name in names:
            units[name]["clauses"][name]["kind"] = "content"
        for group in dataset["queries"][qid]["groups"].values():
            for alternative in group["alternatives"]:
                promote = set(alternative["conditions"]).intersection(names)
                alternative["conditions"] = sorted(
                    set(alternative["conditions"]) - promote
                )
                alternative["content"] = sorted(set(alternative["content"]) | promote)

    for name, (parent, phrase) in SUBSPANS.items():
        unit = units[parent]
        clause = unit["clauses"][parent]
        source = canonical_source(
            read_source(DocumentRef.model_validate(unit["document"]))
        )
        excerpt = source[clause["start"] : clause["end"]]
        need(excerpt.count(phrase) == 1, f"Condition anchor is ambiguous: {name}")
        start = clause["start"] + excerpt.index(phrase)
        end = start + len(phrase)
        unit["clauses"][name] = {
            "start": start,
            "end": end,
            "sha256": digest(phrase),
            "kind": "condition",
        }
        for chunk in mappings["chunks"].values():
            for fragment in list(chunk["fragments"]):
                if fragment["clause"] == parent:
                    left, right = (
                        max(start, fragment["start"]),
                        min(end, fragment["end"]),
                    )
                    if left < right:
                        chunk["fragments"].append(
                            {"start": left, "end": right, "clause": name}
                        )
        qid = parent.split("-", 1)[0]
        for group in dataset["queries"][qid]["groups"].values():
            for alternative in group["alternatives"]:
                if parent in alternative["content"]:
                    alternative["conditions"].append(name)
                    alternative["conditions"].sort()

    query = dataset["queries"]["P06"]
    clause = units["P06-eu1.c1"]["clauses"]["P06-eu1.c1"]
    clause["kind"] = "condition"
    for alternative in query["groups"]["P06-E1"]["alternatives"]:
        alternative["content"].remove("P06-eu1.c1")
        alternative["conditions"].append("P06-eu1.c1")
        alternative["conditions"].sort()

    groups = dataset["queries"]["P08"]["groups"]
    recommendations = groups.pop("P08-parameterized-fallback")["alternatives"]
    groups["P08-prefer-safer-apis"] = {
        "role": "supporting",
        "alternatives": [recommendations[0]],
    }
    groups["P08-interpreter-fallback"] = {
        "role": "optional",
        "alternatives": [recommendations[1]],
    }
    for qid, query in dataset["queries"].items():
        query["required_conditions"] = REQUIRED[qid]
        query["attributes"]["annotation_status"] = (
            "model-annotated, full-pool review provisionally validated"
        )
        for gid, group in query["groups"].items():
            if group["role"] == "required":
                group["authority_sources"] = [
                    "asvs" if gid in ASVS_GROUPS else "cheatsheets"
                ]


def replay(dataset, mappings, pools, judgments, fixtures, score):
    clauses = {cid: unit.clauses[cid] for cid, unit in dataset.clause_units().items()}

    def row(qid, ids, k):
        chunks = [
            RankedChunk(
                cid,
                judgments[qid][cid]["tokens"],
                tuple(mappings.chunks[cid].fragments),
                mappings.chunks[cid].span,
            )
            for cid in ids
        ]
        measured = score(dataset.queries[qid], clauses, chunks, k)
        need(
            measured["ranks"] == [judgments[qid][cid]["judgment"] for cid in ids[:k]],
            f"Scorer labels differ from verified ledger: {qid}/{k}",
        )
        return measured

    benchmarks = {}
    for k in (5, 10):
        methods = {}
        for method in METHODS:
            rows = {}
            times = []
            for qid, query in pools["queries"].items():
                entry = query["methods"][method]
                candidates = entry["ranked"][:k]
                ids = [candidate["id"] for candidate in candidates]
                for candidate in candidates:
                    need(
                        candidate["tokens"]
                        == judgments[qid][candidate["id"]]["tokens"],
                        f"Ranking token count differs: {qid}/{method}",
                    )
                measured = row(qid, ids, k)
                flags = sorted(
                    {
                        flag
                        for cid in ids
                        for flag in judgments[qid][cid]["wrong_branch_conditions"]
                    }
                )
                if score is evaluate:
                    measured.update(
                        ranked_ids=ids,
                        wrong_branch_conditions=flags,
                        latency_ms=latency_summary(entry["latency_ms"]),
                    )
                rows[qid] = measured
                times.extend(entry["latency_ms"])
            methods[method] = {"per_query": rows}
            if score is evaluate:
                methods[method]["aggregate"] = summarize_scores(
                    list(rows.values()), next(iter(rows.values()))["metrics"]
                )
                methods[method]["historical_depth_10_latency_ms"] = latency_summary(
                    times
                )
        benchmarks[str(k)] = methods
    outcomes = {}
    for name, fixture in fixtures.items():
        qid, ids = fixture["query"], fixture["chunk_ids"]
        outcomes[name] = row(qid, ids, len(ids))
        need(
            outcomes[name]["metrics"]["context_tokens"]
            == fixture["supplied_expected"]["Tok"],
            f"Fixture token total differs: {name}",
        )
        if score is evaluate:
            outcomes[name].update(
                query=qid,
                ranked_ids=ids,
                wrong_branch_conditions=sorted(
                    {
                        flag
                        for cid in ids
                        for flag in judgments[qid][cid]["wrong_branch_conditions"]
                    }
                ),
            )
    return benchmarks, outcomes


def compare_legacy(benchmarks, fixtures, audit, label):
    for k, methods in benchmarks.items():
        archived = audit[f"benchmark_{label}_k{k}"]
        for name, method in methods.items():
            rows = method["per_query"]
            need(
                rows == archived[name]["per_query"],
                f"Per-query archive differs: {label}/{k}/{name}",
            )
            for metric, expected in archived[name]["aggregate"].items():
                values = [
                    row["metrics"][metric]
                    for row in rows.values()
                    if row["metrics"][metric] is not None
                ]
                need(
                    len(values) == expected["n"],
                    f"Archive denominator differs: {label}/{k}/{name}/{metric}",
                )
                actual = sum(values) / len(values) if values else None
                matches = (
                    actual is expected["mean"]
                    if actual is None or expected["mean"] is None
                    else isclose(actual, expected["mean"], abs_tol=1e-14)
                )
                need(matches, f"Archive aggregate differs: {label}/{k}/{name}/{metric}")
    for fixture, measured in fixtures.items():
        item = audit["fixtures"][fixture]
        need(
            measured["metrics"] == item[label]
            and measured["ranks"]
            == item["new_ranks" if label == "reviewed" else "old_ranks"],
            f"Archived fixture differs: {label}/{fixture}",
        )


def update_clause_ledger(model, manifest, judgments, *, verify):
    for qid, rows in judgments.items():
        query = model.queries[qid]
        positive = group_clauses(query)
        for cid, row in rows.items():
            clauses = {
                f.clause for f in manifest.chunks[cid].fragments if f.clause in positive
            }
            if verify:
                need(
                    clauses == set(row["reviewed_clauses"]),
                    f"Reviewed clause ledger differs: {qid}/{cid}",
                )
                continue
            row["reviewed_clauses"] = sorted(clauses)
            row["evidence_roles"] = sorted(
                {
                    group.role
                    for group in query.groups.values()
                    if any(
                        (option.content | option.conditions) & clauses
                        for option in group.alternatives
                    )
                }
            )


def validate(source_root):
    supplied = ROOT / "supplied"
    raw, file_hashes = {}, {}
    for name in FILES:
        raw[name], file_hashes[f"{name}.json"] = load_input(supplied / f"{name}.json")
    old, old_mappings, old_judgments = (
        read(ORIGINAL / name)
        for name in ("dataset.json", "mappings.json", "judgments.json")
    )
    pools = read(ORIGINAL / "pools.json")
    fixtures = read(ORIGINAL / "results.json")["fixtures"]
    dataset = raw["dataset_reviewed"]
    mappings = raw["mappings_reviewed"]
    ledger = raw["judgments_reviewed_export"]
    audit = raw["audit_results"]
    counts, prior, first = verify_export(
        old,
        dataset,
        raw["pilot_v2_2_export"],
        ledger,
        raw["judgments_audit_log"],
        old_judgments,
        mappings,
    )
    need(
        counts == audit["contingency_vs_baseline_283"]
        and prior == audit["contingency_vs_baseline_judged_60"]
        and first == audit["contingency_vs_supplied_58"],
        "Archived contingency counts differ.",
    )
    reader = pinned_reader(source_root)
    before = Dataset.model_validate(dataset)
    before_map = ChunkManifest.model_validate(mappings)
    verify_mapping(before, before_map, reader)
    update_clause_ledger(before, before_map, ledger, verify=True)

    original = Dataset.model_validate(old)
    original_map = ChunkManifest.model_validate(old_mappings)
    compare_legacy(
        *replay(
            original, original_map, pools, old_judgments, fixtures, evaluate_legacy
        ),
        audit,
        "baseline",
    )
    compare_legacy(
        *replay(before, before_map, pools, ledger, fixtures, evaluate_legacy),
        audit,
        "reviewed",
    )
    revise_annotations(dataset, mappings, reader)
    final = Dataset.model_validate(dataset)
    final_map = ChunkManifest.model_validate(mappings)
    verify_mapping(final, final_map, reader)
    validate_equivalence(final)
    update_clause_ledger(final, final_map, ledger, verify=False)
    results, final_fixtures = replay(
        final, final_map, pools, ledger, fixtures, evaluate
    )
    totals = Counter(
        row["judgment"] for rows in ledger.values() for row in rows.values()
    )
    return {
        "dataset.json": canonical_model(final),
        "mappings.json": canonical_model(final_map),
        "judgments.json": ledger,
        "results.json": {
            "version": 3,
            "snapshot": pools["snapshot"],
            "annotation_status": "model-annotated, provisionally validated",
            "input_sha256": file_hashes,
            "pool_sha256": sha256((ORIGINAL / "pools.json").read_bytes()).hexdigest(),
            "candidate_pairs": dict(totals),
            "unique_chunks": len(final_map.chunks),
            "required_conditions_by_query": {
                qid: len(q.required_conditions) for qid, q in final.queries.items()
            },
            "archived_reproduction": {
                "query_method_cutoff_cases_per_annotation": 100,
                "fixtures_per_annotation": 5,
                "baseline": True,
                "reviewed": True,
            },
            "benchmark": results,
            "fixtures": final_fixtures,
        },
    }


def main():
    from app.ingestion.corpus import CORPUS_ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, default=CORPUS_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = validate(args.corpus_root)
    args.output.mkdir(exist_ok=True)
    if any((args.output / name).exists() for name in files):
        parser.error("Use fresh artifact paths.")
    for name, data in files.items():
        with (args.output / name).open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(
                data,
                stream,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            stream.write("\n")


if __name__ == "__main__":
    main()
