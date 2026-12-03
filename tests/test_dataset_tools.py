import json
from types import SimpleNamespace

import pytest

from eval import candidate_pool, dataset_tools
from eval.evidence_mapping import digest
from eval.evidence_schema import ChunkManifest, Dataset
from eval.run_evidence import RunConfig, content_fingerprint, verify_dataset_manifest

REVISION = "a" * 40
PIN = "b" * 64
SOURCE = "# Control suite\n## Session\nBind the session to the client.\n## Storage\nEncrypt the records at rest.\n"
SENTENCES = {
    "bind": "Bind the session to the client.",
    "encrypt": "Encrypt the records at rest.",
}


def fixture(split):
    chunk = "bind" if split == "dev" else "encrypt"
    document = {"source": "asvs", "revision": REVISION, "path": "control.md"}
    spans = {}
    for cid, body in SENTENCES.items():
        start = SOURCE.index(body)
        spans[cid] = {"start": start, "end": start + len(body), "sha256": digest(body)}
    clause = f"{chunk}-clause"
    span = spans[chunk]
    dataset = Dataset.model_validate(
        {
            "sources": {"asvs": REVISION},
            "evidence": {
                chunk: {
                    "document": document,
                    "span": span,
                    "clauses": {clause: {**span, "kind": "content"}},
                }
            },
            "queries": {
                chunk: {
                    "question": SENTENCES[chunk],
                    "family": chunk,
                    "split": split,
                    "attributes": {"topic": chunk},
                    "required_conditions": {},
                    "groups": {
                        "required": {
                            "role": "required",
                            "authority_sources": ["asvs"],
                            "alternatives": [{"content": [clause]}],
                        }
                    },
                }
            },
        }
    )
    manifest = ChunkManifest.model_validate(
        {
            "chunks": {
                cid: {
                    "document": document,
                    "span": piece,
                    "fragments": [
                        {"clause": clause, "start": span["start"], "end": span["end"]}
                    ]
                    if cid == chunk
                    else [],
                }
                for cid, piece in spans.items()
            },
        }
    )
    return dataset, manifest


def read_source(document):
    assert document.source == "asvs" and document.revision == REVISION
    return SOURCE.encode()


def fixture_pool(dataset, manifest):
    qid, query = next(iter(dataset.queries.items()))
    rows = [
        candidate_pool.Candidate(
            id=cid,
            document=chunk.document,
            content_sha256=chunk.span.sha256,
            tokens=len(SENTENCES[cid].split()),
            score=1.0,
        )
        for cid, chunk in manifest.chunks.items()
    ]
    return candidate_pool.Pool(
        request=candidate_pool.PoolRequest(
            split=query.split,
            questions={qid: query.question},
            collection_sha256=PIN,
        ),
        rankings={
            qid: {
                method: [] if method == "cheatsheets_sim" else rows
                for method in candidate_pool.METHODS
            }
        },
        provenance={
            "snapshot": {"sha256": PIN},
            "retrieval_settings": candidate_pool.settings(),
        },
    )


def judgment(chunk, reviewer, label, adjudication=False):
    return dataset_tools.Judgment(
        query="bind",
        chunk=chunk,
        reviewer=reviewer,
        label=label,
        reason="fixture",
        adjudication=adjudication,
    )


def test_judgment_import_keeps_unjudged_and_disagreement_separate():
    dataset, manifest = fixture("dev")
    pool = fixture_pool(dataset, manifest)
    votes = [
        judgment("encrypt", "one", "relevant"),
        judgment("encrypt", "two", "irrelevant"),
    ]
    dispute = dataset_tools.import_judgments(dataset, manifest, pool, votes)
    assert dispute["queries"]["bind"]["encrypt"]["judgment"] == "unjudged"
    assert dispute["queries"]["bind"]["bind"]["judgment"] == "unjudged"
    assert dispute["disagreements"] == [
        {"query": "bind", "chunk": "encrypt", "resolved": False}
    ]
    assert dispute["pairwise"] == [
        {"reviewers": ["one", "two"], "compared": 1, "agreed": 0}
    ]
    assert not dataset.queries["bind"].irrelevant_chunks

    votes.append(judgment("encrypt", "chair", "irrelevant", adjudication=True))
    result = dataset_tools.import_judgments(dataset, manifest, pool, votes)
    assert result["disagreements"][0]["resolved"] is True
    assert dataset.queries["bind"].irrelevant_chunks == {"encrypt"}
    assert result["queries"]["bind"]["encrypt"]["ranks"]["bm25"] == 2


def test_import_rejects_unknown_and_conflicting_judgments():
    dataset, manifest = fixture("dev")
    pool = fixture_pool(dataset, manifest)
    vote = judgment("unknown", "one", "irrelevant")
    with pytest.raises(ValueError, match="outside the pool"):
        dataset_tools.import_judgments(dataset, manifest, pool, [vote])
    vote = judgment("bind", "one", "irrelevant")
    with pytest.raises(ValueError, match="multiple labels"):
        dataset_tools.import_judgments(dataset, manifest, pool, [vote, vote])
    result = dataset_tools.import_judgments(dataset, manifest, pool, [vote])
    assert result["queries"]["bind"]["bind"]["needs_mapping_review"]
    assert not dataset.queries["bind"].irrelevant_chunks


def test_cross_split_topics_sections_evidence_and_near_duplicates():
    dev = fixture("dev")
    holdout = fixture("test")
    assert dataset_tools.split_conflicts(dev, holdout, read_source) == []
    other = holdout[0].queries["encrypt"]
    other.attributes["topic"] = ["BiNd"]
    other.question = "Bind the session to the client now."
    reasons = dataset_tools.split_conflicts(dev, holdout, read_source)[0]["reasons"]
    assert reasons == ["topic", "near_duplicate"]

    other.attributes["topic"] = "other"
    other.question = "Encrypted storage"
    other.irrelevant_chunks.add("bind")
    assert dataset_tools.split_conflicts(dev, holdout, read_source) == []

    other.irrelevant_chunks.clear()
    holdout[0].evidence.update(dev[0].evidence)
    other.groups["shared-positive"] = dev[0].queries["bind"].groups["required"]
    assert dataset_tools.split_conflicts(dev, holdout, read_source)[0]["reasons"] == [
        "source_section",
        "evidence",
    ]


def test_section_scan_ignores_headings_in_examples():
    text = "## Real\n~~~ markdown\n## Sample only\n~~~\n### Child\n"
    assert [title for _, title in dataset_tools.sections(text)] == [
        (),
        ("real",),
        ("real", "child"),
    ]


def run_config(split):
    return {
        "split": split,
        "plan": {"doc_subset": ["asvs"], "top_k": 5, "search_mode": "similarity"},
        "cutoffs": [5],
        "collection_sha256": PIN,
    }


def test_prepare_verifies_provenance_and_reproduces_fingerprints(tmp_path):
    dataset, mappings = fixture("dev")
    pool = fixture_pool(dataset, mappings)
    inputs = {
        "dataset": dataset_tools.canonical_model(dataset),
        "mappings": dataset_tools.canonical_model(mappings),
        "pool": pool.model_dump(mode="json"),
        "judgments": [],
        "config": run_config("dev"),
    }
    for name, data in inputs.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    recipe = tmp_path / "recipe.json"
    recipe.write_text(
        json.dumps({key: f"{key}.json" for key in inputs}), encoding="utf-8"
    )
    _, bundle = dataset_tools.prepare(recipe, "dev", read_source)
    _, repeated = dataset_tools.prepare(recipe, "dev", read_source)
    assert bundle == repeated
    manifest = bundle.pop("manifest.json")
    hashes = manifest["artifacts_sha256"]
    assert hashes["dataset.json"] == content_fingerprint(bundle["dataset.json"])
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    config = RunConfig.model_validate(bundle["config.json"])
    assert verify_dataset_manifest(manifest_file, bundle, config)
    bundle["config.json"]["seed"] = 55
    with pytest.raises(ValueError, match="packaged dataset"):
        verify_dataset_manifest(manifest_file, bundle, config)
    inputs["dataset"]["evidence"]["bind"]["span"]["sha256"] = PIN
    (tmp_path / "dataset.json").write_text(
        json.dumps(inputs["dataset"]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SHA-256"):
        dataset_tools.prepare(recipe, "dev", read_source)


def test_bm25_preserves_unicode_query_frequency_and_tie_ordering():
    points = {
        "z": {"page_content": "Straße & session"},
        "a": {"page_content": "STRASSE / session"},
        "n": {"page_content": "else"},
        "p": {"page_content": "other"},
        "q": {"page_content": "third"},
    }
    index = candidate_pool.BM25(points)
    assert candidate_pool.words("Straße path_id: Á") == ["strasse", "path_id", "á"]
    one = index.search("straße")
    two = index.search("Straße STRASSE")
    assert [key for key, _ in one] == ["a", "z", "n", "p", "q"]
    assert one[0][1] > 0 and one[0][1] == one[1][1]
    assert two[0][1] == 2 * one[0][1]
    assert [score for _, score in one[2:]] == [0, 0, 0]
    frequent_index = candidate_pool.BM25(
        {"a": {"page_content": "common a"}, "b": {"page_content": "common b"}}
    )
    assert frequent_index.idf["common"] == pytest.approx(-0.13411982603617503)


def test_pool_preserves_scope_ranks_and_token_counts():
    dataset, chunks = fixture("dev")
    qid = "bind"
    request = candidate_pool.PoolRequest(
        split="dev",
        questions={qid: dataset.queries[qid].question},
        collection_sha256=PIN,
    )
    stored = [
        SimpleNamespace(
            id=cid,
            score=1.0,
            payload={
                "page_content": SENTENCES[cid],
                "metadata": {
                    "source": chunk.document.source,
                    "source_revision": chunk.document.revision,
                    "file": chunk.document.path,
                },
            },
        )
        for cid, chunk in chunks.chunks.items()
    ]

    class Client:
        def scroll(self, *args, **kwargs):
            return stored, None

        def query_points(self, *args, query_filter, **kwargs):
            if query_filter and query_filter.must[0].match.value == "cheatsheets":
                return SimpleNamespace(points=[])
            return SimpleNamespace(points=stored[::-1])

    embed = SimpleNamespace(
        token_count=lambda s: len(s.split()),
        special_tokens=2,
        max_sequence_length=256,
        embed_query=lambda _: [0.2],
    )
    pool = candidate_pool.build_pool(request, Client(), embed)
    assert [c.id for c in pool.rankings[qid]["sim"]] == ["encrypt", "bind"]
    assert pool.rankings[qid]["cheatsheets_sim"] == []
    assert pool.rankings[qid]["asvs_sim"][0].content_sha256 == digest(
        SENTENCES["encrypt"]
    )
    assert pool.rankings[qid]["asvs_sim"][0].tokens == 5


def test_cli_writes_independent_packages(tmp_path, monkeypatch):
    import sys

    for folder, split in (("dev", "dev"), ("holdout", "test")):
        directory = tmp_path / folder
        directory.mkdir()
        dataset, mappings = fixture(split)
        files = {
            "dataset": dataset_tools.canonical_model(dataset),
            "mappings": dataset_tools.canonical_model(mappings),
            "pool": fixture_pool(dataset, mappings).model_dump(mode="json"),
            "judgments": [],
            "config": run_config(split),
        }
        files["recipe"] = {key: f"{key}.json" for key in files}
        for name, data in files.items():
            (directory / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    output = tmp_path / "packages"
    monkeypatch.setattr(dataset_tools, "pinned_reader", lambda _: read_source)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dataset_tools",
            "--dev",
            str(tmp_path / "dev/recipe.json"),
            "--holdout",
            str(tmp_path / "holdout/recipe.json"),
            "--output",
            str(output),
        ],
    )
    dataset_tools.main()
    for folder, qid in (("dev", "bind"), ("holdout", "encrypt")):
        directory = output / folder
        manifest = json.loads((directory / "manifest.json").read_bytes())
        data = json.loads((directory / "dataset.json").read_bytes())
        assert set(data["queries"]) == {qid}
        assert manifest["artifacts_sha256"]["dataset.json"] == content_fingerprint(data)
