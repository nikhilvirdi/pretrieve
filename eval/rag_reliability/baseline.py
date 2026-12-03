"""Frozen BM25 with one isolated generation call and explicit failure handling."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.llm.generator import INSUFFICIENT_CONTEXT
from app.models.query import QueryRequest
from eval.evidence_schema import Spec
from eval.rag_reliability.generation import (
    GroundedDraft,
    Request,
    prepare,
    render,
    schema,
    validate_output,
)
from eval.retrieval_study.static_validation import OUTPUT as STUDY
from eval.static_retrieval.baseline import StaticRetriever


class ReliableConfig(Spec):
    generation_mode: str

    def resolve(self) -> None:
        schema(self.generation_mode)


@dataclass(frozen=True)
class Result:
    status: str
    answer: str | None
    sources: list[dict]
    failure: str | None = None


class ReliableRAG:
    """Run the frozen retrieval route without planning, caching or semantic scoring."""

    def __init__(
        self,
        retriever: StaticRetriever,
        generate: Callable[[str, Request], dict],
        settings: ReliableConfig,
    ):
        settings.resolve()
        self.retriever = retriever
        self.generate = generate
        self.settings = settings

    @classmethod
    def open(
        cls, settings: Path, generate: Callable[[str, Request], dict]
    ) -> "ReliableRAG":
        config = ReliableConfig.model_validate_json(settings.read_bytes())
        return cls(
            StaticRetriever.open(config_path=STUDY / "c-frozen" / "selected.json"),
            generate,
            config,
        )

    def answer(self, question: str) -> Result:
        query = QueryRequest(question=question).question
        result = self.retriever.retrieve(query)
        if not result.documents:
            return Result("insufficient", INSUFFICIENT_CONTEXT, [])
        request = prepare(query, result.documents)
        mode = self.settings.generation_mode
        try:
            response = self.generate(mode, request)
            if response.get("failure"):
                return Result("unavailable", None, request.sources, "generation_failed")
            value = validate_output(mode, response["validated"], request)
        except (ValueError, TypeError, KeyError):
            return Result("unavailable", None, request.sources, "invalid_output")
        status = (
            value.status
            if isinstance(value, GroundedDraft)
            else ("insufficient" if value.insufficient_context else "answered")
        )
        return Result(status, render(value), request.sources)
