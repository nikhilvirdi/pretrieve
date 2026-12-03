from threading import get_ident

import pytest
from starlette.testclient import TestClient

from app.llm.answer import INSUFFICIENT_CONTEXT, GeneratedAnswer
from app.llm.provider import ProviderError
from app.main import app
from app.request_limits import QueryDeadlineExceeded


@pytest.mark.parametrize("path", ["/query", "/v2/query"])
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": " "},
        {"question": "x" * 1001},
        {"question": 123},
        {"question": "safe", "extra": "private"},
    ],
)
def test_invalid_request_returns_safe_422(serving, path, body):
    with TestClient(app) as client:
        response = client.post(path, json=body)
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"
    assert "input" not in response.text and "private" not in response.text
    assert len(response.headers["x-request-id"]) == 32
    serving.assert_not_called()


def test_versioned_contract_passage_provenance_and_worker(serving):
    owner = get_ident()

    def generate(evidence):
        assert get_ident() != owner
        assert '"question": "  control  "' in evidence.context
        return GeneratedAnswer("Use the control. [S2]", ("S2",), False)

    serving.side_effect = generate
    with TestClient(app) as client:
        responses = [
            client.post(path, json={"question": "  control  "})
            for path in ("/query", "/v2/query")
        ]
        spec = client.get("/openapi.json").json()
    assert spec["paths"]["/query"]["post"]["deprecated"]
    assert "StaticQueryResponse" in spec["components"]["schemas"]
    for response in responses:
        assert response.status_code == 200
        wire = response.json()
        assert set(wire) == {
            "api_version",
            "answer",
            "outcome",
            "citations",
            "passages",
            "index_version",
            "latency",
        }
        assert wire["api_version"] == "2"
        assert wire["outcome"] == "answered"
        assert wire["citations"] == ["S2"]
        assert wire["index_version"] == "a" * 64
        assert wire["latency"]["request_ms"] >= wire["latency"]["retrieval_ms"] >= 0
        assert wire["latency"]["generation_ms"] >= 0
        assert [passage["citation_id"] for passage in wire["passages"]] == ["S1", "S2"]
        assert len({passage["chunk_id"] for passage in wire["passages"]}) == 2
        for passage in wire["passages"]:
            assert passage["source"] == "asvs"
            assert passage["source_revision"] in passage["source_url"]
            assert passage["source_url"].startswith("https://github.com/")
            assert passage["source_span"]["end"] == 7
            assert passage["license"] == "CC-BY-SA-4.0"
            assert passage["context_tokens"] == 450


@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        (ProviderError("groq", "invalid_output"), 502, "invalid_upstream_response"),
        (ProviderError("groq", "provider_error"), 502, "upstream_failure"),
        (ProviderError("groq", "rate_limit"), 503, "rate_limit"),
        (ProviderError("groq", "timeout"), 504, "upstream_timeout"),
        (QueryDeadlineExceeded("private detail"), 504, "query_timeout"),
        (RuntimeError("private detail"), 500, "internal_error"),
    ],
)
def test_error_maps_to_safe_response(serving, failure, status, code):
    serving.side_effect = failure
    with TestClient(app) as client:
        response = client.post("/v2/query", json={"question": "control"})
    assert response.status_code == status
    assert response.json()["code"] == code
    assert "private detail" not in response.text


def test_empty_retrieval_abstains_without_generation(serving):
    with TestClient(app) as client:
        wire = client.post("/v2/query", json={"question": "zxqvunknown"}).json()
    assert wire["outcome"] == "insufficient_evidence"
    assert wire["answer"] == INSUFFICIENT_CONTEXT
    assert wire["citations"] == wire["passages"] == []
    assert wire["latency"]["generation_ms"] is None
    serving.assert_not_called()


def test_provider_abstention_preserves_retrieved_provenance(serving):
    serving.return_value = GeneratedAnswer(INSUFFICIENT_CONTEXT, (), True)
    with TestClient(app) as client:
        wire = client.post("/v2/query", json={"question": "control"}).json()
    assert wire["outcome"] == "insufficient_evidence"
    assert wire["citations"] == [] and wire["passages"]
