"""Map frozen outputs to common source spans and score anchored retrieval."""

from collections import Counter, defaultdict

from eval.evidence_mapping import RankedChunk, verified_span
from eval.evidence_metrics import evaluate, is_irrelevant
from eval.final_evaluation.capture import read_rows
from eval.final_evaluation.local_static import LOCAL
from eval.final_evaluation.preflight import STATIC_CONFIG
from eval.final_evaluation.protocol import MATCHED_CAP, MATCHED_K, OUTPUT, load
from eval.final_evaluation.release import package
from eval.retrieval_study.static_validation import relevance
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.baseline import load_config, open_tokenizer
from eval.static_retrieval.chunking import structured_passages
from eval.static_retrieval.common import checkpoint, offline, read_checkpoint
from eval.static_retrieval.passages import (
    baseline_passages,
    documents,
    fit_context,
    map_passages,
)


def inputs(local=False):
    root = LOCAL if local else OUTPUT
    rows = (
        {
            path.stem: read_checkpoint(path)
            for path in sorted((LOCAL / "rows").glob("*.json"))
        }
        if local
        else read_rows()
    )
    manifest = read_checkpoint(
        LOCAL / "manifest.json" if local else OUTPUT / "d-e-native-manifest.json"
    )
    if content_fingerprint(rows) != manifest["native_sha256"]:
        raise ValueError("Retrieval outputs differ from the sealed capture.")
    return rows, root, manifest


def inventory(holdout, ids):
    config = load_config(STATIC_CONFIG)
    count = open_tokenizer(config)
    sources = list(documents())
    native = baseline_passages(sources, count)
    structure = structured_passages(
        sources,
        count,
        target=config.child_pack_target,
        maximum=config.child_content_limit,
        parent_target=config.parent_target,
    )
    universe = native | structure.parents | structure.enriched
    passages = {key: universe[key] for key in sorted(ids)}
    maps = map_passages(passages, holdout)
    text = {(ref.source, ref.path): source for ref, source in sources}
    for key, passage in passages.items():
        anchor = maps[key]
        body = verified_span(
            text[anchor.document.source, anchor.document.path], anchor.span
        )
        if passage.body != body:
            raise ValueError(f"Recreated passage anchor disagrees for {key}.")
        if key in holdout.mappings.chunks and holdout.mappings.chunks[key] != anchor:
            original = holdout.mappings.chunks[key]
            if (
                original.document != anchor.document
                or original.span != anchor.span
                or any(piece not in anchor.fragments for piece in original.fragments)
            ):
                raise ValueError(
                    f"Recreated mapping disagrees with frozen mapping for {key}."
                )
    tokens = {key: count(passage.text) for key, passage in passages.items()}
    return passages, maps, tokens, structure.parent_by_child, set(native)


def judge(query, id_, item, mapping, previous):
    if id_ in previous and previous[id_]["judgment"] in ("relevant", "irrelevant"):
        return previous[id_]["judgment"], "frozen passage judgment"
    positive = {
        clause
        for group in query.groups.values()
        for alt in group.alternatives
        for clause in alt.content | alt.conditions
    }
    if any(piece.clause in positive for piece in item.fragments):
        return "relevant", "exact fragment overlap with frozen positive source clause"
    if is_irrelevant(item, query):
        return (
            "irrelevant",
            "exact negative chunk or fully covered frozen negative span",
        )
    source = mapping.document.source
    if all(
        group.authority_sources is not None and source not in group.authority_sources
        for group in query.groups.values()
    ):
        return (
            "unjudged",
            "outside declared group authority; other relevance remains unknown",
        )
    return (
        "unjudged",
        "no frozen judgment or exact anchor; semantic relevance unresolved",
    )


def score_retrieval(local=False):
    offline()
    _, key = load()
    holds = package(key)
    captures, root, manifest = inputs(local)
    if (
        key != manifest["protocol_sha256"]
        or holds.provenance["manifest_sha256"] != manifest["holdout_manifest_sha256"]
    ):
        raise ValueError("Scoring input provenance differs from frozen release.")
    proxy_path = root / ("proxy" if local else "candidate-proxy")
    proxies = {
        path.stem: read_checkpoint(path).get("scopes", {})
        for path in proxy_path.glob("*.json")
    }
    final = defaultdict(set)
    raw_by_case = {}
    for name, row in captures.items():
        if not row["retrieval_ok"]:
            continue
        qid = row["query"]
        passage_ids = [item["metadata"]["chunk_id"] for item in row["documents"]]
        final[qid].update(passage_ids)
        if row["arm"] == "D":
            child, candidates = [
                [key for key, _ in row[stage]]
                for stage in ("candidate_ranking", "parent_ranking")
            ]
        else:
            scope = "/".join(sorted(row["plan"]["doc_subset"]))
            child = []
            candidates = [key for key, _ in proxies[qid][scope]["rank"]]
        raw_by_case[name] = passage_ids, candidates, child
    ids = {
        value
        for lists in raw_by_case.values()
        for ranking in lists
        for value in ranking
    }
    passages, mappings, tokens, parents, legacy = inventory(holds, ids)
    ranked = {
        id_: RankedChunk(id_, tokens[id_], tuple(value.fragments), value.span)
        for id_, value in mappings.items()
    }
    directory = root / "retrieval-scores"
    checkpoint(
        directory / "passages.json.gz",
        {
            id_: {
                "mapping": mappings[id_].model_dump(mode="json"),
                "tokens": tokens[id_],
                "heading": passage.heading,
                "body": passage.body,
                "prefix": passage.prefix,
                "parent": parents.get(id_),
                "representation": "original-chunk"
                if id_ in legacy
                else "enriched-child"
                if id_ in parents
                else "parent",
            }
            for id_, passage in passages.items()
        },
    )
    pool, queue = defaultdict(dict), {}
    pools = defaultdict(set)
    for name, runs in raw_by_case.items():
        pools[captures[name]["query"]].update(key for ids in runs for key in ids)
    for qid, members in sorted(pools.items()):
        query = holds.dataset.queries[qid]
        for id_ in sorted(members):
            label, reason = judge(
                query, id_, ranked[id_], mappings[id_], holds.judgments["queries"][qid]
            )
            blind = content_fingerprint(["supplementary-v1", qid, id_])[:20]
            pool[qid][id_] = {"review_id": blind, "label": label, "reason": reason}
            if label == "unjudged":
                item = passages[id_]
                queue[blind] = {
                    "question": query.question,
                    "text": item.text,
                    "document": item.document.model_dump(mode="json"),
                    "heading": item.heading,
                }
    checkpoint(directory / "supplementary-judgments.json.gz", pool)
    checkpoint(directory / "unresolved-blind-pool.json.gz", queue)
    clause_units = holds.dataset.clause_units()
    clauses = {name: value.clauses[name] for name, value in clause_units.items()}
    result = {}
    for name, row in captures.items():
        query = holds.dataset.queries[row["query"]]
        summary = {
            "arm": row["arm"],
            "query": row["query"],
            "intent": str(query.attributes["intent"]),
            "predicted_intent": row["classified"],
            "cache_hit": row["cache_hit"],
            "cache_creator": row["cache_creator"],
            "failure": row["failure"],
            "retrieval_ok": row["retrieval_ok"],
            "native": None,
            "matched": None,
        }
        result[name] = summary
        if not row["retrieval_ok"]:
            continue
        qid = row["query"]
        native, candidate, child = raw_by_case[name]
        for document in row["documents"]:
            id_ = document["metadata"]["chunk_id"]
            if (
                passages[id_].text != document["page_content"]
                or tokens[id_] != document["content_tokens"]
            ):
                raise ValueError(
                    f"Returned text or token count differs for {name}/{id_}."
                )
        matched = fit_context(native, tokens.__getitem__, MATCHED_K, MATCHED_CAP)
        reach = evaluate(
            query, clauses, [ranked[id_] for id_ in candidate], max(1, len(candidate))
        )
        required = {
            name for name, group in query.groups.items() if group.role == "required"
        }
        candidate_misses = required.difference(reach["completed"])
        for comparison, ids in (("native", native), ("matched", matched)):
            evaluation = evaluate(
                query, clauses, [ranked[id_] for id_ in ids], max(1, len(ids))
            )
            ordered = [pool[qid][id_]["label"] for id_ in ids]
            same_unit = [
                pool[qid][id_]["label"]
                for id_ in final[qid]
                if bool(id_ in legacy) == (row["arm"] != "D")
            ]
            bounds = relevance(ordered, same_unit, max(1, len(ids)))
            metrics = evaluation["metrics"] | {
                "precision_lower": bounds["p_low"],
                "precision_upper": bounds["p_high"],
                "judgment_coverage": bounds["coverage"],
            }
            if row["arm"] != "D":
                metrics |= {
                    name: bounds[name]
                    for name in ("mrr_low", "mrr_high", "ndcg_low", "ndcg_high")
                }
            final_misses = required.difference(evaluation["completed"])
            summary[comparison] = evaluation | {
                "metrics": metrics,
                "returned": ids,
                "labels": ordered,
                "missing_required_groups": sorted(final_misses),
                "candidate_misses": sorted(candidate_misses & final_misses),
                "context_selection_misses": sorted(final_misses - candidate_misses),
                "coverage_unresolved_passages": ordered.count("unjudged"),
            }
        summary["candidate_ids"] = candidate
        summary["child_ids"] = child
        summary["retrieval_ms"] = row["duration_ms"]["retrieval"]
        if row["arm"] != "D":
            summary["candidate_proxy"] = (
                proxies[qid][scope]
                if (scope := "/".join(sorted(row["plan"]["doc_subset"])))
                else None
            )
    checkpoint(directory / "per-query.json.gz", result)
    checkpoint(
        directory / "manifest.json",
        {
            "protocol_sha256": key,
            "native_sha256": manifest["native_sha256"],
            "passages": len(passages),
            "blind_unresolved": len(queue),
            "judgment_counts": Counter(
                entry["label"] for row in pool.values() for entry in row.values()
            ),
            "supplementary_provenance": "Deterministic anchored reviewer, identity and exact span checks, prior model-assisted frozen labels. Unresolved pairs remain unjudged and ranking bounds reflect them.",
            "per_query_sha256": content_fingerprint(result),
        },
    )
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-static", action="store_true")
    score_retrieval(parser.parse_args().local_static)
