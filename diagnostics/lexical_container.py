"""Run the image with an in-process provider double and real HTTP requests."""

import json
import os
import shutil
import socket
import sys
from importlib.metadata import distributions
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import uvicorn
from langchain_core.runnables import RunnableLambda

from app.llm import provider
from app.llm.answer import AnswerDraft
from app.main import app
from app.serving_config import ServingSettings


def main() -> None:
    assert os.getuid() == 10001
    assert socket.if_nameindex() == [(1, "lo")]
    index_path = ServingSettings().lexical_index_path
    assert os.access(index_path, os.R_OK), (
        f"UID {os.getuid()} cannot read the packaged lexical index at {index_path}."
    )
    assert shutil.which("git") is None
    assert not any(
        Path(name).exists()
        for name in (".env", ".git", ".cache", "eval", "RESEARCH.md", "data", "tests")
    )
    installed = {dist.metadata["Name"].lower() for dist in distributions()}
    assert not {
        "langchain",
        "langchain-huggingface",
        "langchain-qdrant",
        "qdrant-client",
        "redis",
        "sentence-transformers",
        "torch",
        "transformers",
        "tokenizers",
    }.intersection(installed)
    assert not any(
        Path(name).exists()
        for name in (
            "app/pipeline.py",
            "app/classifier",
            "app/planning",
            "app/cache",
            "app/retriever",
            "app/ingestion",
            "app/lexical/build.py",
            "uv.lock",
            "pyproject.toml",
        )
    )

    def generate(prompt):
        context = json.loads(prompt.to_messages()[1].content)
        if context["question"].startswith("fixture malformed"):
            return {"invalid": "provider response"}
        if context["question"].startswith("fixture forged"):
            return AnswerDraft(
                answer="Fixture answer",
                citation_ids=["S99"],
                insufficient_context=False,
            )
        return AnswerDraft(
            answer="Fixture answer",
            citation_ids=[context["excerpts"][0]["citation_id"]],
            insufficient_context=False,
        )

    chat = Mock()
    chat.with_structured_output.return_value = RunnableLambda(generate)
    provider.ChatGroq = Mock(return_value=chat)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=8000, access_log=False)
    )
    thread = Thread(target=server.run, daemon=True)
    client = build_opener(ProxyHandler({}))

    def request(path, question=None):
        data = (
            json.dumps({"question": question}).encode()
            if question is not None
            else None
        )
        req = Request(
            f"http://127.0.0.1:8000{path}", data, {"Content-Type": "application/json"}
        )
        try:
            response = client.open(req, timeout=3)
        except HTTPError as error:
            response = error
        with response:
            return response.status, json.load(response)

    thread.start()
    try:
        limit = monotonic() + 30
        while not server.started and thread.is_alive() and monotonic() < limit:
            sleep(0.05)
        assert server.started, (
            "Uvicorn did not complete startup within the smoke timeout."
        )
        assert request("/health") == (200, {"status": "ok"})
        assert request("/ready") == (200, {"status": "ready"})
        status, answer = request(
            "/v2/query", "What does ASVS require for business logic validation?"
        )
        assert status == 200 and answer["outcome"] == "answered"
        assert answer["api_version"] == "2" and answer["citations"] == ["S1"]
        assert answer["passages"][0]["source"] == "asvs"
        assert (
            answer["passages"][0]["source_revision"]
            in answer["passages"][0]["source_url"]
        )
        assert len(answer["index_version"]) == 64
        status, empty = request("/query", "qzxvnotanindexedword")
        assert (
            status == 200
            and empty["outcome"] == "insufficient_evidence"
            and not empty["passages"]
        )
        assert (
            request("/v2/query", "fixture malformed control")[1]["code"]
            == "invalid_upstream_response"
        )
        assert (
            request("/v2/query", "fixture forged control")[1]["code"]
            == "invalid_upstream_response"
        )
        assert request("/v2/query", " ")[0] == 422
        assert not {
            "app.pipeline",
            "app.cache.plan_cache",
            "app.ingestion.ingest",
            "app.retriever.retriever",
            "app.classifier.classifier",
            "app.planning.planner",
            "eval",
            "redis",
            "qdrant_client",
            "sentence_transformers",
            "transformers",
        }.intersection(sys.modules)
        chat.with_structured_output.assert_called_once_with(
            AnswerDraft, method="json_schema", strict=True
        )
        print(
            json.dumps(
                {
                    "status": "passed",
                    "index_version": answer["index_version"],
                    "uid": os.getuid(),
                    "installed_distributions": len(installed),
                }
            )
        )
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert not thread.is_alive()


if __name__ == "__main__":
    main()
