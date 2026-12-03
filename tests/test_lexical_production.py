import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import AsyncMock, Mock
from zipfile import ZipFile

import pytest
from httpx import ConnectTimeout
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError
from starlette.testclient import TestClient

from app import main
from app.lexical.artifact import MANIFEST_MEMBER, MANIFEST_SHA256, canonical_json
from app.lexical.build import _publish
from app.lexical.retrieval import LexicalRetriever
from app.llm import provider
from app.llm.answer import AnswerDraft

ARTIFACT = Path(__file__).resolve().parents[1] / "build/lexical/pretrieve-v1.zip"


def test_ranking_ties_mapping_and_whole_prefix_budget(lexical_index):
    result = lexical_index.retrieve("control control")
    assert [key for key, _ in result.child_ranking] == sorted(
        lexical_index.parent_by_child
    )
    assert len(result.child_ranking) == 5
    assert len(result.parent_ranking) == 4
    assert [doc.id for doc in result.documents] == list(lexical_index.parents)[:2]
    assert result.tokens == 900
    assert lexical_index.retrieve("testoovnotindexed").documents == ()
    with pytest.raises(ValueError):
        lexical_index.retrieve("  ")


def valid_settings(monkeypatch):
    monkeypatch.setenv("INFERENCE_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "fixture")


def assert_unready():
    with TestClient(main.app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").status_code == 503
        response = client.post("/v2/query", json={"question": "control"})
        assert response.status_code == 503
        assert response.json()["code"] == "unavailable"


@pytest.mark.parametrize("file_content", [None, b"not an index"])
def test_missing_or_corrupt_index(monkeypatch, tmp_path, file_content):
    valid_settings(monkeypatch)
    index = tmp_path / "index.zip"
    if file_content is not None:
        index.write_bytes(file_content)
    monkeypatch.setenv("LEXICAL_INDEX_PATH", str(index))
    generator = Mock()
    monkeypatch.setattr(main, "AnswerGenerator", generator)
    assert_unready()
    generator.assert_not_called()


@pytest.mark.skipif(
    not ARTIFACT.is_file(),
    reason="Run the offline artifact builder to verify packaged ZIP corruption",
)
@pytest.mark.parametrize(
    "damage",
    [
        "version",
        "tokenizer",
        "checksum",
        "repinned_index",
        "repinned_notice",
        "unexpected_path",
    ],
)
def test_packaged_artifact_validates_inventory_version_and_integrity(
    monkeypatch, tmp_path, damage
):
    valid_settings(monkeypatch)
    assert len(LexicalRetriever.open(ARTIFACT).version) == 64
    with ZipFile(ARTIFACT) as archive:
        contents = {entry: archive.read(entry) for entry in archive.namelist()}
    manifest = json.loads(contents[MANIFEST_MEMBER])
    if damage == "version":
        manifest["schema_version"] = 2
    elif damage == "tokenizer":
        contents.pop("tokenizer/vocab.txt")
    elif damage == "checksum":
        contents["notices/attribution.txt"] += b"unexpected byte"
    elif damage == "unexpected_path":
        contents["../fixture.txt"] = contents.pop("notices/attribution.txt")
    else:
        member = (
            "index.json" if damage == "repinned_index" else "notices/attribution.txt"
        )
        contents[member] += b" "
        data = contents[member]
        manifest["files"][member] = {
            "sha256": sha256(data).hexdigest(),
            "size": len(data),
        }
    contents[MANIFEST_MEMBER] = canonical_json(manifest)
    index = tmp_path / "index.zip"
    with ZipFile(index, "w") as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    monkeypatch.setenv("LEXICAL_INDEX_PATH", str(index))
    assert_unready()


def test_directory_is_not_a_serving_artifact(monkeypatch, tmp_path, caplog):
    valid_settings(monkeypatch)
    monkeypatch.setenv("LEXICAL_INDEX_PATH", str(tmp_path))
    assert_unready()
    assert any(
        getattr(record, "reason", "") == "invalid_index_path"
        for record in caplog.records
    )


@pytest.mark.skipif(
    not ARTIFACT.is_file(), reason="Build the serving index before testing rollback."
)
def test_failed_publication_preserves_old_bytes_and_valid_artifact_restores_readiness(
    monkeypatch, tmp_path
):
    valid_settings(monkeypatch)
    monkeypatch.setattr(main, "AnswerGenerator", Mock())
    index = tmp_path / "index.zip"
    monkeypatch.setenv("LEXICAL_INDEX_PATH", str(index))
    original = ARTIFACT.read_bytes()
    index.write_bytes(original)
    with ZipFile(ARTIFACT) as archive:
        members = {entry: archive.read(entry) for entry in archive.namelist()}

    with monkeypatch.context() as blocked:
        blocked.setattr(
            "app.lexical.build.os.replace", Mock(side_effect=PermissionError("fixture"))
        )
        with pytest.raises(PermissionError):
            _publish(index, members)
    assert index.read_bytes() == original
    assert list(tmp_path.glob("*.tmp")) == []

    index.write_bytes(b"incomplete archive")
    assert_unready()
    assert _publish(index, members) == MANIFEST_SHA256
    assert index.read_bytes() == original
    with TestClient(main.app) as client:
        assert client.get("/ready").status_code == 200


@pytest.mark.parametrize("failure", ["configuration", "generator"])
def test_invalid_provider_settings_or_initialization(
    monkeypatch, lexical_index, failure
):
    monkeypatch.setattr(main.LexicalRetriever, "open", Mock(return_value=lexical_index))
    valid_settings(monkeypatch)
    if failure == "configuration":
        monkeypatch.setenv("GROQ_MODEL", "invalid model")
    generator = Mock(side_effect=RuntimeError("private initialization detail"))
    monkeypatch.setattr(main, "AnswerGenerator", generator)
    assert_unready()
    assert generator.call_count == (failure == "generator")


def test_repeated_lifespans_open_once_close_transports(monkeypatch, lexical_index):
    valid_settings(monkeypatch)
    load = Mock(return_value=lexical_index)
    monkeypatch.setattr(main.LexicalRetriever, "open", load)
    sync_clients = [Mock(), Mock()]
    async_clients = [Mock(aclose=AsyncMock()), Mock(aclose=AsyncMock())]
    monkeypatch.setattr(provider, "DefaultHttpxClient", Mock(side_effect=sync_clients))
    monkeypatch.setattr(
        provider, "DefaultAsyncHttpxClient", Mock(side_effect=async_clients)
    )
    chat = Mock()
    monkeypatch.setattr(provider, "ChatGroq", chat)
    for iteration in range(2):
        with TestClient(main.app) as client:
            assert client.get("/ready").status_code == 200
            assert client.get("/ready").status_code == 200
            assert load.call_count == iteration + 1
            assert chat.call_count == iteration + 1
            assert not sync_clients[iteration].close.called
        assert main.app.state.pipeline is None
        sync_clients[iteration].close.assert_called_once()
        async_clients[iteration].aclose.assert_awaited_once()


@pytest.mark.parametrize(
    ("output", "code"),
    [
        (
            AnswerDraft(
                answer="Text [S99]", citation_ids=["S1"], insufficient_context=False
            ),
            "invalid_upstream_response",
        ),
        (
            AnswerDraft(answer="Text", citation_ids=["S3"], insufficient_context=False),
            "invalid_upstream_response",
        ),
        ({"answer": "Malformed"}, "invalid_upstream_response"),
        (ConnectTimeout("private failure"), "upstream_timeout"),
        (AttributeError("private defect"), "internal_error"),
    ],
)
def test_structured_generation_failure_through_http(
    monkeypatch, lexical_index, output, code, caplog
):
    valid_settings(monkeypatch)
    monkeypatch.setenv("INFERENCE_RETRIES", "1")
    monkeypatch.setattr(main.LexicalRetriever, "open", Mock(return_value=lexical_index))
    invoke = (
        Mock(side_effect=output)
        if isinstance(output, Exception)
        else Mock(return_value=output)
    )
    chat = Mock()
    chat.return_value.with_structured_output.return_value = RunnableLambda(
        lambda prompt: invoke(prompt)
    )
    monkeypatch.setattr(provider, "ChatGroq", chat)
    otherwise = Mock()
    monkeypatch.setattr(provider, "ChatGoogleGenerativeAI", otherwise)
    with TestClient(main.app) as client:
        assert client.get("/ready").status_code == 200
        response = client.post("/v2/query", json={"question": "control"})
        assert response.json()["code"] == code and "private" not in response.text
        assert client.get("/ready").status_code == 200
    assert invoke.call_count == (2 if isinstance(output, ConnectTimeout) else 1)
    otherwise.assert_not_called()
    if isinstance(output, AnswerDraft):
        assert any(
            getattr(record, "reason", "") == "invalid_citation"
            for record in caplog.records
        )


def test_structured_output_cannot_coerce_abstention_flag():
    with pytest.raises(ValidationError, match="boolean"):
        AnswerDraft.model_validate(
            {
                "answer": "",
                "citation_ids": [],
                "insufficient_context": "true",
            }
        )
