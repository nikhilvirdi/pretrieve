"""Verify source anchors, convert the model export, and score saved pilot pools."""

import argparse
import json
import os
import re
from collections import defaultdict
from functools import cache
from hashlib import sha256
from math import log2
from pathlib import Path
from statistics import mean

import yaml
from langchain_core.documents import Document

from eval.evidence_mapping import digest, map_result, pinned_reader, verify_mapping
from eval.evidence_metrics import evaluate_legacy as evaluate
from eval.evidence_schema import ChunkManifest, Dataset
from eval.pilot_v2_1.pool import METHODS, ROOT, cache_source
from eval.run_evidence import json_bytes, latency_summary

CUTOFF = 5
ROLE_GRADE = {"required": 3, "supporting": 2, "optional": 1}


def save(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(data, output, ensure_ascii=True, indent=2, sort_keys=True)
        output.write("\n")


def anchor(text, selector):
    lines = text.splitlines(keepends=True)
    if isinstance(selector, int):
        selector = [selector, selector]
    first, end, *more = selector
    start = sum(map(len, lines[: first - 1]))
    segment = lines[first - 1].rstrip("\n")
    if isinstance(end, int):
        segment = "".join(lines[first - 1 : end]).rstrip("\n")
    else:
        if segment.count(end) != 1:
            raise ValueError(f"Expected one source cue at {selector}: {segment}")
        local = segment.index(end)
        stop = (
            segment.index(more[0], local) + len(more[0]) if more else local + len(end)
        )
        segment = segment[local:stop]
        start += local
    return {"start": start, "end": start + len(segment), "sha256": digest(segment)}


def resolve(prefix, points):
    matches = [key for key in points if key.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one collection ID for {prefix}: {matches}")
    return matches[0]


def make_dataset(raw, review, selectors, points, read, count_tokens):
    revisions = {
        name: item["revision"] for name, item in raw["corpus_snapshot"].items()
    }
    dataset = {"sources": revisions, "evidence": {}, "queries": {}}
    audits = {}
    for question in raw["pilot_questions"]:
        qid = question["id"]
        groups = {}
        by_unit = {}
        original = {e["eu_id"]: e for e in question["evidence_units"]}
        extras = {
            key: info
            for key, info in selectors["additional_units"].items()
            if info["query"] == qid
        }
        for key, entry in (original | extras).items():
            spec = selectors["units"][key] if key in original else entry
            source, path = entry["file"].split("/", 1)
            revision = revisions[source]
            text = read(source, revision, path)
            doc = {"source": source, "revision": revision, "path": path}
            if key in original:
                left, right = entry["char_span"]
                declared = text[left:right]
                declared_span = anchor(text, entry["lines"])
                listed_group = [
                    g["eq_id"]
                    for g in question["equivalence_groups"]
                    if key in g["member_units"]
                ]
                audits[key] = {
                    "revision_match": entry["revision"] == revision,
                    "declared_sha256": digest(declared),
                    "declared_prefix_match": digest(declared).startswith(
                        entry["sha256_prefix"]
                    ),
                    "declared_tokens": entry["tokens"],
                    "observed_slice_tokens": count_tokens(declared),
                    "observed_line_span": declared_span,
                    "declared_offsets_match_lines": (left, right)
                    == (declared_span["start"], declared_span["end"]),
                    "declared_group": entry["eq_id"],
                    "listed_groups": listed_group,
                    "original_clause_ids": [
                        clause["clause_id"] for clause in entry["clauses"]
                    ],
                    "excluded": spec.get("exclude"),
                }
                if not audits[key]["revision_match"]:
                    raise ValueError(f"Revision mismatch in {key}")
            if spec.get("exclude"):
                continue

            span = anchor(text, spec.get("lines", entry["lines"]))
            required_asvs = spec.get("asvs") or (
                (entry["asvs_id"], entry["asvs_level"])
                if entry.get("asvs_id")
                else None
            )
            clauses = {
                cid: dict(anchor(text, selector), kind=kind)
                for cid, (kind, selector) in spec["clauses"].items()
            }
            unit = {"document": doc, "span": span, "clauses": clauses.copy()}
            if required_asvs:
                unit["asvs"] = {
                    "identifier": required_asvs[0],
                    "level": required_asvs[1],
                }
            for cid in spec.get("detach_conditions", []):
                clause = unit["clauses"].pop(cid)
                dataset["evidence"][f"{key}-condition"] = {
                    "document": doc,
                    "span": {k: clause[k] for k in ("start", "end", "sha256")},
                    "clauses": {cid: clause},
                }
            dataset["evidence"][key] = unit
            group_id = spec.get("group", entry.get("eq_id"))
            content = sorted(
                cid for cid, c in clauses.items() if c["kind"] == "content"
            )
            conditions = sorted(
                cid for cid, c in clauses.items() if c["kind"] == "condition"
            )
            alt = {"content": content, "conditions": conditions}
            by_unit[key] = alt
            if group_id:
                role = entry.get("necessity", "supporting")
                groups.setdefault(group_id, {"role": role, "alternatives": []})[
                    "alternatives"
                ].append(alt)
            if key in audits:
                audits[key].update(
                    {
                        "validated_span": span,
                        "validated_group": group_id,
                        "validated_clause_ids": sorted(clauses),
                    }
                )
        for group_id, alternatives in selectors["additional_alternatives"].items():
            if group_id not in groups:
                continue
            for entry in alternatives:
                original_alt = by_unit[entry["from_unit"]]
                substitutions = entry["substitute"]
                groups[group_id]["alternatives"].append(
                    {
                        key: sorted(substitutions.get(cid, cid) for cid in values)
                        for key, values in original_alt.items()
                    }
                )
        dataset["queries"][qid] = {
            "question": question["question"],
            "split": "pilot",
            "family": question["topic_cluster"],
            "attributes": dict(
                question["attributes"], annotation_status=review["annotation_status"]
            ),
            "groups": groups,
            "aspects": {
                a["aspect_id"]: a["required_eq_groups"] for a in question["aspects"]
            },
            "irrelevant_chunks": sorted(
                resolve(p, points) for p in review["negative_review"].get(qid, {})
            ),
        }
    return Dataset.model_validate(dataset), audits


def chunk_offset(source, page_content, title):
    hits = [m.start() for m in re.finditer(re.escape(page_content), source)]
    if len(hits) > 1:
        headings = list(re.finditer(r"^#{1,6}[ \t]+(.+)$", source, flags=re.MULTILINE))
        hits = [
            start
            for start in hits
            if next(
                (m[1].strip() for m in reversed(headings) if m.start() <= start), None
            )
            == title
        ]
    if len(hits) != 1:
        raise ValueError(f"Cannot uniquely anchor a stored chunk in section {title}")
    return hits[0]


def make_manifest(dataset, points, keys, read):
    units = defaultdict(list)
    for unit in dataset.evidence.values():
        doc = unit.document
        units[doc.source, doc.revision, doc.path].extend(unit.clauses.items())
    chunks = {}
    for key in sorted(keys):
        point = points[key]
        m = point["metadata"]
        document = (m["source"], m["source_revision"], m["file"])
        source = read(*document)
        text = point["page_content"]
        start = chunk_offset(source, text, m["section_title"])
        end = start + len(text)
        chunks[key] = {
            "document": dict(
                zip(("source", "revision", "path"), document, strict=True)
            ),
            "span": {"start": start, "end": end, "sha256": digest(text)},
            # Only complete, reviewed claims are projected. Cross-chunk evidence can
            # still complete a group by providing different whole clauses.
            "fragments": [
                {"clause": cid, "start": clause.start, "end": clause.end}
                for cid, clause in sorted(units[document])
                if start <= clause.start and clause.end <= end
            ],
        }
    return ChunkManifest.model_validate({"chunks": chunks})


def fixture_inputs(md, points):
    records = {}
    for line in md.splitlines():
        if not line.startswith("| **") or "REG-" not in line:
            continue
        fixture, qid = re.search(r"(REG-\d+).+?\(\W*(P\d+)", line).groups()
        ids = [
            resolve(prefix, points)
            for prefix in re.findall(r"([0-9a-f]{8})-\.\.\.", line)
        ]
        gains, ideal = [
            json.loads(v) for v in re.findall(r"\[[0-3](?:,[0-3])+\]", line)[:2]
        ]
        expected = dict(
            re.findall(
                r"(E-Rec|P@5|nDCG|MRR|Asp|Cond|Red|Tok)=([0-9.]+|N/A)",
                line.split("|")[4],
            )
        )
        records[fixture] = {
            "query": qid,
            "chunk_ids": ids,
            "supplied_gains": gains,
            "supplied_ideal": ideal,
            "supplied_expected": {
                key: None if value == "N/A" else float(value)
                for key, value in expected.items()
            },
        }
    if len(records) != 5 or any(
        len(row["chunk_ids"]) != CUTOFF for row in records.values()
    ):
        raise ValueError(
            "Fixture export differs from the expected five top-five lists."
        )
    return records


def independent_fixture(query, ranked):
    """Check the scorer with whole-clause sets, explicit per-rank completions and arithmetic."""
    alternatives = {
        name: [a.content | a.conditions for a in group.alternatives]
        for name, group in query.groups.items()
    }
    roles = {name: group.role for name, group in query.groups.items()}
    chunks = [set(fragment.clause for fragment in chunk.fragments) for chunk in ranked]
    positive = set.union(
        *(part for options in alternatives.values() for part in options)
    )
    label = [
        "relevant"
        if ids & positive
        else "irrelevant"
        if chunk.id in query.irrelevant_chunks
        else "unjudged"
        for chunk, ids in zip(ranked, chunks, strict=True)
    ]
    prefix_sets = [set()] + [
        set.union(*chunks[:i]) & positive for i in range(1, 1 + len(chunks))
    ]
    prefixes = [
        {
            group_name
            for group_name, options in alternatives.items()
            if any(need <= seen for need in options)
        }
        for seen in prefix_sets
    ]
    gains = [
        max(
            (2 ** ROLE_GRADE[roles[name]] - 1 for name in current - previous), default=0
        )
        for previous, current in zip(prefixes[:-1], prefixes[1:], strict=True)
    ]
    ideal = sorted(
        (2 ** ROLE_GRADE[role] - 1 for role in roles.values()), reverse=True
    )[:CUTOFF]
    relevance = label.count("relevant")
    final = prefixes[-1]
    must = {name for name, role in roles.items() if role == "required"}
    eligible = {
        name
        for name in must
        if any(a.conditions for a in query.groups[name].alternatives)
        and any(a.content <= prefix_sets[-1] for a in query.groups[name].alternatives)
    }

    def discount(values):
        return sum(gain / log2(i + 2) for i, gain in enumerate(values))

    redundant = 0
    for i, status in enumerate(label):
        if status != "relevant":
            continue
        still_useful = set().union(
            *[
                option
                for group in alternatives.keys() - prefixes[i]
                for option in alternatives[group]
            ]
        )
        if not ((prefix_sets[i + 1] - prefix_sets[i]) & still_useful):
            redundant += 1
    return {
        "metrics": {
            "evidence_recall": len(must & final) / len(must),
            "precision": relevance / CUTOFF,
            "ndcg": discount(gains) / discount(ideal),
            "mrr": next(
                (1 / i for i, groups in enumerate(prefixes[1:], 1) if groups), 0
            ),
            "aspect_coverage": sum(groups <= final for groups in query.aspects.values())
            / len(query.aspects)
            if query.aspects
            else None,
            "conditional_completeness": len(eligible & final) / len(eligible)
            if eligible
            else None,
            "evidence_redundancy": redundant / relevance if relevance else None,
            "context_tokens": sum(chunk.tokens for chunk in ranked),
            "judgment_coverage": (len(label) - label.count("unjudged")) / len(label),
        },
        "completed_by_rank": [sorted(groups) for groups in prefixes[1:]],
        "rank_labels": label,
        "canonical_gains": gains,
        "canonical_ideal": ideal,
    }


def compare_fixtures(fixtures, dataset, clauses, ranked):
    outcomes = {}
    for name, entry in fixtures.items():
        query = dataset.queries[entry["query"]]
        chunks = [ranked[key] for key in entry["chunk_ids"]]
        measured = evaluate(query, clauses, chunks, CUTOFF)
        expected = independent_fixture(query, chunks)
        if (
            expected["metrics"] != measured["metrics"]
            or expected["rank_labels"] != measured["ranks"]
        ):
            raise ValueError(f"Independent expectation differs for {name}")
        discounted = [
            sum(grade / log2(i + 2) for i, grade in enumerate(entry[key]))
            for key in ("supplied_gains", "supplied_ideal")
        ]
        outcomes[name] = {
            **entry,
            "implemented": measured,
            "independent": expected,
            "supplied_vectors_recomputed_linear_ndcg": discounted[0] / discounted[1],
        }
    return outcomes


def run_benchmark(pools, dataset, clauses, ranked, wrong_branch):
    bench = {}
    for method in METHODS:
        rows = {}
        for qid, q in dataset.queries.items():
            entry = pools["queries"][qid]["methods"][method]
            ids = [candidate["id"] for candidate in entry["ranked"]]
            score = evaluate(q, clauses, [ranked[key] for key in ids], CUTOFF)
            flags = sorted(
                {
                    cond
                    for key in ids[:CUTOFF]
                    for cond in wrong_branch[qid].get(key, [])
                }
            )
            rows[qid] = dict(
                score,
                ranked_ids=ids[:CUTOFF],
                latency_ms=latency_summary(entry["latency_ms"]),
                wrong_branch_conditions=flags,
            )
        aggregate = {}
        for metric in next(iter(rows.values()))["metrics"]:
            values = [
                r["metrics"][metric]
                for r in rows.values()
                if r["metrics"][metric] is not None
            ]
            aggregate[metric] = dict(
                mean=mean(values) if values else None, n=len(values)
            )
        bench[method] = {
            "per_query": rows,
            "aggregate": aggregate,
            "latency_ms": latency_summary(
                [
                    ms
                    for q in pools["queries"].values()
                    for ms in q["methods"][method]["latency_ms"]
                ]
            ),
        }
    return bench


def stable_dataset(dataset):
    data = dataset.model_dump(mode="json")
    for question in data["queries"].values():
        question.pop("required_conditions")
        question["irrelevant_clauses"].sort()
        question["irrelevant_chunks"].sort()
        for members in question["aspects"].values():
            members.sort()
        for group in question["groups"].values():
            group.pop("authority_sources")
            for alternative in group["alternatives"]:
                alternative["content"].sort()
                alternative["conditions"].sort()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payloads", type=Path, required=True)
    parser.add_argument("--pools", type=Path, default=ROOT / "pools.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = ("dataset.json", "mappings.json", "judgments.json", "results.json")
    if any((args.output / name).exists() for name in names):
        parser.error("Use an output directory without prior generated files.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    from app.ingestion.corpus import CORPUS_ROOT
    from app.retriever.retriever import _embeddings

    raw = yaml.safe_load((ROOT / "supplied/pilot-v2.1.yaml").read_bytes())
    review = yaml.safe_load((ROOT / "review.yaml").read_bytes())
    selectors = yaml.safe_load((ROOT / "anchors.yaml").read_bytes())
    pools = json.loads(args.pools.read_bytes())
    points = json.loads(args.payloads.read_bytes())
    if sha256(json_bytes(points)).hexdigest() != pools["payload_sha256"]:
        raise ValueError("Saved payloads differ from the reconstruction input.")
    raw_judgments = {
        q["id"]: {j["chunk_id"]: j for j in q["baseline_chunk_judgments"]}
        for q in raw["pilot_questions"]
    }
    fixtures = fixture_inputs(
        (ROOT / "supplied/regression-fixtures.md").read_text(encoding="utf-8"), points
    )
    read = cache_source(CORPUS_ROOT)
    token_count = cache(_embeddings().token_count)
    dataset, audit = make_dataset(raw, review, selectors, points, read, token_count)
    clause_index = {
        cid: unit.clauses[cid] for cid, unit in dataset.clause_units().items()
    }
    candidates = {}
    for qid, q in pools["queries"].items():
        candidates[qid] = (
            {c["id"] for m in q["methods"].values() for c in m["ranked"]}
            | {c["id"] for c in q["source_anchors"]}
            | set(raw_judgments[qid])
            | {
                key
                for row in fixtures.values()
                if row["query"] == qid
                for key in row["chunk_ids"]
            }
        )
    manifest = make_manifest(dataset, points, set.union(*candidates.values()), read)
    verify_mapping(dataset, manifest, pinned_reader(CORPUS_ROOT))
    ranked = {
        key: map_result(Document(**points[key]), manifest, token_count)
        for key in manifest.chunks
    }
    for q in pools["queries"].values():
        for entry in q["source_anchors"] + [
            c for m in q["methods"].values() for c in m["ranked"]
        ]:
            key = entry["id"]
            doc = manifest.chunks[key].document
            if (entry["source"], entry["revision"], entry["file"]) != (
                doc.source,
                doc.revision,
                doc.path,
            ) or entry["tokens"] != ranked[key].tokens:
                raise ValueError(
                    f"Saved pool metadata or token count differs for {key}"
                )
    judgments = {}
    wrong_branch = {}
    for qid, keys in candidates.items():
        question = dataset.queries[qid]
        wrong_branch[qid] = {
            resolve(prefix, points): conditions
            for prefix, conditions in review["wrong_branch"].get(qid, {}).items()
        }
        judgments[qid] = {}
        for key in sorted(keys):
            status = evaluate(question, clause_index, [ranked[key]], 1)["ranks"][0]
            source = raw_judgments[qid].get(key)
            positive_clauses = {
                cid
                for group in question.groups.values()
                for a in group.alternatives
                for cid in a.content | a.conditions
            }
            judgments[qid][key] = {
                "judgment": status,
                "tokens": ranked[key].tokens,
                "reviewed_clauses": [
                    f.clause
                    for f in ranked[key].fragments
                    if f.clause in positive_clauses
                ],
                "review_basis": "exact reviewed clause"
                if status == "relevant"
                else "explicit review"
                if status == "irrelevant"
                else "no verified judgment",
                "wrong_branch_conditions": wrong_branch[qid].get(key, []),
                "supplied": source,
                "supplied_tokens_match": source["chunk_tokens"] == ranked[key].tokens
                if source
                else None,
            }
    report = {
        "cutoff": CUTOFF,
        "annotation_status": review["annotation_status"],
        "snapshot": pools["snapshot"],
        "span_audit": audit,
        "benchmark": run_benchmark(pools, dataset, clause_index, ranked, wrong_branch),
        "fixtures": compare_fixtures(fixtures, dataset, clause_index, ranked),
    }
    for name, data in zip(
        names,
        (stable_dataset(dataset), manifest.model_dump(mode="json"), judgments, report),
        strict=True,
    ):
        save(args.output / name, data)


if __name__ == "__main__":
    main()
