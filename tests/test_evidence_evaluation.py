import json
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from eval.evidence_mapping import (
    canonical_source,
    digest,
    pinned_reader,
    verify_mapping,
)
from eval.evidence_schema import ChunkManifest, Dataset, DocumentRef
from eval.run_evidence import RunConfig, load_input, run

REVISION = "a" * 40
OTHER_REVISION = "b" * 40


@pytest.fixture
def fixture_data():
    asvs = (
        "| **1.1.1** | Rotate signing keys | 2 |\n"
        "Only on managed devices.\nNotify the owner.\nUse blue labels. Extra context."
    )
    cheat = "Switch the signing key.\nFor managed devices only.\nPublish the log.\nArchive the notice."
    texts = {"asvs": asvs, "cheatsheets": cheat}
    refs = {
        name: {"source": name, "revision": revision, "path": f"{name}.md"}
        for name, revision in (("asvs", REVISION), ("cheatsheets", OTHER_REVISION))
    }

    def span(source, text):
        start = texts[source].index(text)
        return {"start": start, "end": start + len(text), "sha256": digest(text)}

    def unit(source, text, clauses, asvs=None):
        return {
            "document": refs[source],
            "span": span(source, text),
            "asvs": asvs,
            "clauses": {
                name: {**span(source, phrase), "kind": kind}
                for name, (phrase, kind) in clauses.items()
            },
        }

    gold = {
        "required-key": {
            "role": "required",
            "alternatives": [
                {"content": ["key"], "conditions": ["key-scope"]},
                {"content": ["alt-key"], "conditions": ["alt-scope"]},
            ],
        },
        "required-notice": {
            "role": "required",
            "alternatives": [{"content": ["notify"]}],
        },
        "support-log": {"role": "supporting", "alternatives": [{"content": ["log"]}]},
        "optional-archive": {
            "role": "optional",
            "alternatives": [{"content": ["archive"]}],
        },
    }
    dataset = {
        "sources": {name: ref["revision"] for name, ref in refs.items()},
        "evidence": {
            "asvs-row": unit(
                "asvs",
                "| **1.1.1** | Rotate signing keys | 2 |\nOnly on managed devices.",
                {
                    "key": ("Rotate signing keys", "content"),
                    "key-scope": ("Only on managed devices.", "condition"),
                },
                asvs={"identifier": "1.1.1", "level": 2},
            ),
            "alt": unit(
                "cheatsheets",
                "Switch the signing key.\nFor managed devices only.",
                {
                    "alt-key": ("Switch the signing key.", "content"),
                    "alt-scope": ("For managed devices only.", "condition"),
                },
            ),
            "notice": unit(
                "asvs",
                "Notify the owner.",
                {"notify": ("Notify the owner.", "content")},
            ),
            "unrelated": unit(
                "asvs", "Use blue labels.", {"blue": ("Use blue labels.", "content")}
            ),
            "log": unit(
                "cheatsheets",
                "Publish the log.",
                {"log": ("Publish the log.", "content")},
            ),
            "archive": unit(
                "cheatsheets",
                "Archive the notice.",
                {"archive": ("Archive the notice.", "content")},
            ),
        },
        "queries": {
            "q-test": {
                "question": "What should happen when keys rotate?",
                "family": "key-rotation",
                "split": "test",
                "attributes": {
                    "intent": ["policy", "howto"],
                    "multi_source": True,
                    "difficulty": 2,
                },
                "groups": gold,
                "required_conditions": {"managed-devices": ["key-scope", "alt-scope"]},
                "aspects": {
                    "key": ["required-key"],
                    "notification": ["required-notice"],
                    "both": ["required-key", "required-notice"],
                },
                "irrelevant_clauses": ["blue"],
                "irrelevant_chunks": ["explicit-negative"],
            },
            "q-dev": {
                "question": "Who needs notice?",
                "family": "notification",
                "split": "dev",
                "groups": {"required-notice": gold["required-notice"]},
                "required_conditions": {},
            },
        },
    }
    entries = {}
    docs = {}

    def chunk(chunk_id, source, text, fragments):
        ref = refs[source]
        entries[chunk_id] = {
            "document": ref,
            "span": span(source, text),
            "fragments": [
                {"clause": label, "start": positions["start"], "end": positions["end"]}
                for label, phrase in fragments
                for positions in [span(source, phrase)]
            ],
        }
        docs[chunk_id] = Document(
            page_content=text,
            metadata={
                "chunk_id": chunk_id,
                "source": source,
                "source_revision": ref["revision"],
                "file": ref["path"],
            },
        )

    chunk("prefix", "asvs", "Rotate ", [("key", "Rotate ")])
    chunk("suffix", "asvs", "signing keys", [("key", "signing keys")])
    chunk("gap-suffix", "asvs", "keys", [("key", "keys")])
    chunk("key", "asvs", "Rotate signing keys", [("key", "Rotate signing keys")])
    chunk(
        "condition",
        "asvs",
        "Only on managed devices.",
        [("key-scope", "Only on managed devices.")],
    )
    chunk(
        "alt-key",
        "cheatsheets",
        "Switch the signing key.",
        [("alt-key", "Switch the signing key.")],
    )
    chunk(
        "alt-condition",
        "cheatsheets",
        "For managed devices only.",
        [("alt-scope", "For managed devices only.")],
    )
    chunk("notify", "asvs", "Notify the owner.", [("notify", "Notify the owner.")])
    chunk("negative", "asvs", "Use blue labels.", [("blue", "Use blue labels.")])
    chunk(
        "mixed",
        "asvs",
        "Use blue labels. Extra context.",
        [("blue", "Use blue labels.")],
    )
    chunk("explicit-negative", "asvs", "Extra context.", [])
    chunk("log", "cheatsheets", "Publish the log.", [("log", "Publish the log.")])
    chunk(
        "archive",
        "cheatsheets",
        "Archive the notice.",
        [("archive", "Archive the notice.")],
    )
    docs["unmapped"] = docs["key"].model_copy(
        update={"metadata": {**docs["key"].metadata, "chunk_id": "unmapped"}}
    )

    def read(document):
        assert refs[document.source] == document.model_dump()
        # Offsets use canonical code points independently of BOM and line endings.
        return b"\xef\xbb\xbf" + texts[document.source].replace("\n", "\r\n").encode()

    return dataset, {"chunks": entries}, docs, read


def evaluate_ranking(fixture_data, ids, cutoffs, repeats=1, split="test", depth=8):
    data, chunks, docs, read = fixture_data
    dataset = Dataset.model_validate(data)
    manifest = ChunkManifest.model_validate(chunks)
    verify_mapping(dataset, manifest, read)
    config = RunConfig.model_validate(
        {
            "split": split,
            "plan": {
                "doc_subset": ["asvs", "cheatsheets"],
                "top_k": depth,
                "search_mode": "mmr",
            },
            "cutoffs": cutoffs,
            "seed": 7,
            "repeats": repeats,
            "collection_sha256": "c" * 64,
        }
    )
    calls = []

    def retrieve(plan, question):
        assert plan.top_k == depth
        calls.append(question)
        return [docs[name] for name in ids]

    return run(
        dataset, manifest, config, retrieve, lambda text: len(text.split())
    ), calls


def test_composition_and_missing_condition(fixture_data):
    report, _ = evaluate_ranking(
        fixture_data, ["prefix", "suffix", "condition", "notify"], [1, 2, 3, 4, 5]
    )
    at = report["rows"][0]["at_k"]
    assert at["1"]["complete_clauses"] == []
    assert at["2"]["complete_clauses"] == ["key"]
    assert at["2"]["metrics"]["required_condition_coverage"] == 0
    assert at["2"]["metrics"]["evidence_recall"] == 0
    assert at["3"]["metrics"]["evidence_recall"] == 0.5
    assert at["3"]["metrics"]["required_condition_coverage"] == 1
    assert at["3"]["metrics"]["mrr"] == pytest.approx(1 / 3)
    assert at["4"]["metrics"]["evidence_recall"] == 1
    assert at["4"]["metrics"]["aspect_coverage"] == 1
    assert at["5"]["metrics"]["precision"] == 0.8
    assert at["5"]["metrics"]["context_tokens"] == 10


def test_gap_and_unmapped_overlap_do_not_complete_a_clause(fixture_data):
    report, _ = evaluate_ranking(
        fixture_data, ["prefix", "gap-suffix", "unmapped", "condition"], [4]
    )
    row = report["rows"][0]["at_k"]["4"]
    assert row["completed"] == []
    assert row["complete_clauses"] == ["key-scope"]
    assert row["ranks"] == ["relevant", "relevant", "unjudged", "relevant"]


def test_alternatives_do_not_mix_conditions_or_add_second_recall_credit(fixture_data):
    report, _ = evaluate_ranking(
        fixture_data,
        ["key", "alt-condition", "alt-key", "alt-key", "condition", "notify"],
        [2, 3, 5, 6],
    )
    at = report["rows"][0]["at_k"]
    assert at["2"]["metrics"]["evidence_recall"] == 0
    assert at["3"]["metrics"]["evidence_recall"] == 0.5
    assert at["5"]["metrics"]["evidence_recall"] == 0.5
    assert at["5"]["metrics"]["evidence_redundancy"] == 2 / 5
    assert at["6"]["metrics"]["evidence_recall"] == 1
    assert at["6"]["metrics"]["mrr"] == 1 / 3


def test_unjudged_and_negative_ranks_keep_original_positions(fixture_data):
    report, _ = evaluate_ranking(
        fixture_data,
        ["unmapped", "negative", "mixed", "explicit-negative", "notify"],
        [5, 8],
    )
    row = report["rows"][0]["at_k"]["5"]
    assert row["ranks"] == [
        "unjudged",
        "irrelevant",
        "unjudged",
        "irrelevant",
        "relevant",
    ]
    assert row["judgments"] == {"relevant": 1, "irrelevant": 2, "unjudged": 2}
    assert row["metrics"]["judgment_coverage"] == 3 / 5
    assert row["metrics"]["precision"] == 1 / 5
    assert row["metrics"]["mrr"] == 1 / 5
    assert 0 < row["metrics"]["ndcg"] < 1
    assert report["rows"][0]["at_k"]["8"]["metrics"]["precision"] == 1 / 8


def test_graded_ndcg_and_optional_evidence(fixture_data):
    report, _ = evaluate_ranking(fixture_data, ["archive", "log", "notify"], [1, 3])
    at = report["rows"][0]["at_k"]
    assert at["1"]["metrics"]["ndcg"] == pytest.approx(1 / 7)
    assert at["1"]["metrics"]["evidence_recall"] == 0
    assert at["3"]["metrics"]["evidence_recall"] == 0.5
    assert at["3"]["completed"] == [
        "optional-archive",
        "required-notice",
        "support-log",
    ]


def test_missing_primary_cannot_raise_required_condition_coverage(fixture_data):
    data = fixture_data[0]
    query = data["queries"]["q-test"]
    query["groups"]["required-notice"] = deepcopy(query["groups"]["required-notice"])
    data["evidence"]["unrelated"]["clauses"]["blue"]["kind"] = "condition"
    query["irrelevant_clauses"] = []
    query["groups"]["required-notice"]["alternatives"][0]["conditions"] = ["blue"]
    query["required_conditions"]["blue-labels-only"] = ["blue"]
    both, _ = evaluate_ranking(fixture_data, ["key", "condition", "notify"], [3])
    missing, _ = evaluate_ranking(fixture_data, ["key", "condition"], [3])
    empty, _ = evaluate_ranking(fixture_data, [], [3])
    for result, primary, secondary in (
        (both, (1, 2), (1, 2)),
        (missing, (1, 2), (1, 1)),
        (empty, (0, 2), (0, 0)),
    ):
        row = result["rows"][0]["at_k"]["3"]
        for name, pair in (
            ("required_condition_coverage", primary),
            ("primary_evidence_conditioned_completeness", secondary),
        ):
            counts = row["completeness"][name]
            assert (counts["numerator"], counts["denominator"]) == pair
            assert row["metrics"][name] == (pair[0] / pair[1] if pair[1] else None)
            assert (
                result["aggregate"]["3"]["completeness"][name]["denominator"] == pair[1]
            )


def test_condition_witnesses_count_once_without_swapping_group_branches(fixture_data):
    report, _ = evaluate_ranking(
        fixture_data, ["key", "alt-condition", "condition"], [2, 3]
    )
    first = report["rows"][0]["at_k"]["2"]
    second = report["rows"][0]["at_k"]["3"]
    assert first["metrics"]["required_condition_coverage"] == 1
    assert first["metrics"]["primary_evidence_conditioned_completeness"] == 0
    assert first["metrics"]["evidence_recall"] == 0
    assert second["completeness"]["required_condition_coverage"]["numerator"] == 1
    assert second["metrics"]["primary_evidence_conditioned_completeness"] == 1


@pytest.mark.parametrize(
    "witnesses",
    (
        {},
        {"unknown": ["key"]},
        {"first": ["key-scope"], "second": ["alt-scope"]},
        {"first": ["key-scope", "alt-scope"], "duplicate": ["key-scope"]},
    ),
)
def test_condition_contract_rejects_missing_untyped_or_split_witnesses(
    fixture_data, witnesses
):
    dataset = fixture_data[0]
    dataset["queries"]["q-test"]["required_conditions"] = witnesses
    with pytest.raises(ValidationError, match="condition|Condition"):
        Dataset.model_validate(dataset)


def test_required_source_authority_rejects_cross_source_alternative(fixture_data):
    dataset = fixture_data[0]
    dataset["queries"]["q-test"]["groups"]["required-key"]["authority_sources"] = [
        "asvs"
    ]
    with pytest.raises(ValidationError, match="outside its declared authority"):
        Dataset.model_validate(dataset)


def test_empty_rankings_and_split_isolation(fixture_data):
    report, calls = evaluate_ranking(fixture_data, [], [1, 5], repeats=2, split="dev")
    assert calls == ["Who needs notice?"] * 2
    assert [row["query_id"] for row in report["rows"]] == ["q-dev"] * 2
    assert report["aggregate"]["5"]["metrics"]["judgment_coverage"] == {
        "mean": None,
        "n": 0,
    }
    assert report["rows"][0]["at_k"]["5"]["metrics"] == {
        "evidence_recall": 0.0,
        "precision": 0.0,
        "ndcg": 0.0,
        "mrr": 0.0,
        "aspect_coverage": None,
        "required_condition_coverage": None,
        "primary_evidence_conditioned_completeness": None,
        "evidence_redundancy": None,
        "context_tokens": 0,
        "judgment_coverage": None,
    }
    assert report["retrieval_latency"]["mean_ms"] >= 0


@pytest.mark.parametrize(("depth", "recall", "precision"), [(3, 0.5, 0.6), (5, 1, 0.8)])
def test_variable_retrieval_depth_keeps_scoring_cutoff(
    fixture_data, depth, recall, precision
):
    pool = ["prefix", "suffix", "condition", "notify", "unmapped"]
    report, _ = evaluate_ranking(fixture_data, pool[:depth], [5], depth=depth)
    row = report["rows"][0]["at_k"]["5"]
    assert row["metrics"]["evidence_recall"] == recall
    assert row["metrics"]["precision"] == precision
    assert sum(row["judgments"].values()) == depth


@pytest.mark.parametrize(
    "mutation", ["family", "question", "missing_cond", "unknown_clause", "same_content"]
)
def test_invalid_label_schema(fixture_data, mutation):
    data, *_ = fixture_data
    data = deepcopy(data)
    test, dev = data["queries"]["q-test"], data["queries"]["q-dev"]
    if mutation == "family":
        dev["family"] = test["family"]
    elif mutation == "question":
        dev["question"] = "  " + test["question"].upper().replace(" ", "  ") + "  "
    elif mutation == "missing_cond":
        test["groups"]["required-key"]["alternatives"][0]["conditions"] = []
    elif mutation == "unknown_clause":
        test["groups"]["required-notice"]["alternatives"][0]["content"] = ["missing"]
    else:
        test["groups"]["double-count"] = test["groups"]["required-key"]
    with pytest.raises(ValidationError):
        Dataset.model_validate(data)


@pytest.mark.parametrize(
    "mutation",
    ["hash", "revision", "path", "range", "level", "fragment", "duplicate", "negative"],
)
def test_invalid_provenance(fixture_data, mutation):
    data, chunks, _, read = deepcopy(fixture_data)
    if mutation == "hash":
        data["evidence"]["asvs-row"]["span"]["sha256"] = "0" * 64
    elif mutation == "revision":
        chunks["chunks"]["key"]["document"]["revision"] = "f" * 40
    elif mutation == "path":
        chunks["chunks"]["key"]["document"]["path"] = "../asvs.md"
    elif mutation == "range":
        chunks["chunks"]["key"]["span"]["end"] = 10_000
    elif mutation == "level":
        data["evidence"]["asvs-row"]["asvs"]["level"] = 3
    elif mutation == "fragment":
        chunks["chunks"]["prefix"]["fragments"][0]["end"] += 1
    elif mutation == "duplicate":
        data["evidence"]["notice"]["clauses"]["duplicate"] = data["evidence"]["notice"][
            "clauses"
        ]["notify"]
    else:
        data["queries"]["q-test"]["irrelevant_chunks"] = ["key"]

    with pytest.raises(ValueError):
        verify_mapping(
            Dataset.model_validate(data), ChunkManifest.model_validate(chunks), read
        )


def test_retrieved_payload_must_match_its_mapped_hash(fixture_data):
    fixture_data[2]["key"].page_content += " changed"
    with pytest.raises(ValueError, match="differs from its verified mapping"):
        evaluate_ranking(fixture_data, ["key"], [1])


def test_read_pinned_git_blob_and_canonicalize(tmp_path, monkeypatch):
    (tmp_path / "asvs" / ".git").mkdir(parents=True)
    ref = DocumentRef(source="asvs", path="a.md", revision=REVISION)

    def git(args, *, check, capture_output):
        assert args[-3:] == ["cat-file", "blob", f"{REVISION}:a.md"]
        assert not check and capture_output
        return SimpleNamespace(returncode=0, stdout=b"\xef\xbb\xbfA\r\nB\rC")

    monkeypatch.setattr("eval.evidence_mapping.subprocess.run", git)
    assert canonical_source(pinned_reader(tmp_path)(ref)) == "A\nB\nC"


def test_json_input_preserves_checksum_and_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "data.json"
    raw = json.dumps({"a": 1}).encode()
    path.write_bytes(raw)
    assert load_input(path) == ({"a": 1}, sha256(raw).hexdigest())
    path.write_bytes(b'{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_input(path)
