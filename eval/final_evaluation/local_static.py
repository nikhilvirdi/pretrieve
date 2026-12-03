"""Capture an explicitly local-only A/D retrieval comparison when egress is blocked."""

from eval.final_evaluation.capture import candidate_proxy, native
from eval.final_evaluation.preflight import STATIC_CONFIG
from eval.final_evaluation.protocol import OUTPUT, load
from eval.final_evaluation.release import RELEASE, package
from eval.run_evidence import content_fingerprint
from eval.static_retrieval.baseline import StaticRetriever, open_tokenizer
from eval.static_retrieval.common import checkpoint, offline, read_checkpoint

LOCAL = OUTPUT / "local-static"


def run():
    offline()
    _, key = load()
    holdout = package(key)
    release = read_checkpoint(RELEASE)
    if release["protocol_sha256"] != key or release["holdout"] != holdout.provenance:
        raise ValueError("The release differs from the local static inputs.")
    engine = StaticRetriever.open(config_path=STATIC_CONFIG)
    count = open_tokenizer(engine.config)
    rows = {}
    for qid in release["ordered_questions"]:
        question = holdout.dataset.queries[qid].question
        matched = []
        for arm in (arm for arm in release["arm_order"][qid] if arm in "AD"):
            name = f"{qid}-{arm}"
            path = LOCAL / "rows" / f"{name}.json"
            if path.exists():
                row = read_checkpoint(path)
            else:
                row = native(arm, qid, question, False, None, engine, count, None, {})
                row["protocol_sha256"] = key
                checkpoint(path, row)
            matched.append(row)
            rows[name] = row
        probe = LOCAL / "proxy" / f"{qid}.json"
        if not probe.exists():
            checkpoint(probe, candidate_proxy(qid, question, matched))
    checkpoint(
        LOCAL / "manifest.json",
        {
            "protocol_sha256": key,
            "holdout_manifest_sha256": holdout.provenance["manifest_sha256"],
            "rows": len(rows),
            "native_sha256": content_fingerprint(rows),
            "scope": "Local static holdout capture, read-only Qdrant and in-process BM25. No provider or Redis access.",
        },
    )


if __name__ == "__main__":
    run()
