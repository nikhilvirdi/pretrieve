import logging
from dataclasses import dataclass
from time import perf_counter

from app.lexical.retrieval import LexicalRetriever
from app.llm.answer import (
    INSUFFICIENT_CONTEXT,
    AnswerGenerator,
    GeneratedAnswer,
    prepare_generation,
)
from app.models.static import RetrievedPassage, StaticLatency, StaticQueryResponse
from app.observability.tracing import capture_observations, observe
from app.request_limits import check_deadline

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class StaticPipeline:
    retriever: LexicalRetriever
    generator: AnswerGenerator

    def answer(
        self, question: str, started_at: float, request_id: str
    ) -> StaticQueryResponse:
        start = perf_counter()
        with observe("retrieval", as_type="retriever") as span:
            retrieved = self.retriever.retrieve(question)
            span.metadata.update(
                candidate_ranking_ms=round(retrieved.ranking_ms, 2),
                parent_selection_ms=round(retrieved.selection_ms, 2),
                retrieved_chunks=len(retrieved.documents),
                returned_context_tokens=retrieved.tokens,
            )
        retrieval_ms = (perf_counter() - start) * 1000
        LOGGER.info(
            "retrieval_complete",
            extra={
                **span.metadata,
                "request_id": request_id,
                "retrieval_ms": round(retrieval_ms, 2),
            },
        )
        check_deadline()
        evidence = prepare_generation(question, retrieved.documents)
        generation_ms = None
        answer = GeneratedAnswer(INSUFFICIENT_CONTEXT, (), True)
        if retrieved.documents:
            began = perf_counter()
            with capture_observations() as attempts:
                try:
                    with observe("generation"):
                        answer = self.generator.generate(evidence)
                finally:
                    generation_ms = (perf_counter() - began) * 1000
                    _log_generation(attempts, generation_ms, request_id)
        check_deadline()
        passages = tuple(
            RetrievedPassage.model_validate(
                document.metadata | {"citation_id": source.citation_id}
            )
            for document, source in zip(
                retrieved.documents, evidence.sources, strict=True
            )
        )
        return StaticQueryResponse(
            answer=answer.answer,
            outcome="insufficient_evidence" if answer.abstained else "answered",
            citations=answer.citations,
            passages=passages,
            index_version=self.retriever.version,
            latency=StaticLatency(
                request_ms=round((perf_counter() - started_at) * 1000, 2),
                retrieval_ms=round(retrieval_ms, 2),
                generation_ms=round(generation_ms, 2)
                if generation_ms is not None
                else None,
            ),
        )


def _log_generation(observations: list[dict], duration: float, request_id: str) -> None:
    attempts = [row for row in observations if row["type"] == "generation"]
    totals = [row["usage"]["total"] for row in attempts if "total" in row["usage"]]
    coverage = [
        row["metadata"].get("usage_coverage", {}).get("total", {}) for row in attempts
    ]
    http_counts = [row["metadata"].get("http_attempt_count") for row in attempts]
    retry_counts = [row["metadata"].get("retry_count") for row in attempts]
    known_http_counts = [count for count in http_counts if count is not None]
    known_retries = [count for count in retry_counts if count is not None]
    LOGGER.info(
        "generation_metrics",
        extra={
            "request_id": request_id,
            "generation_ms": round(duration, 2),
            "generation_attempts": len(attempts),
            "provider_failures": sum(row["failure"] is not None for row in attempts),
            "provider_fallbacks": sum(
                row["metadata"].get("fallback") is True for row in attempts
            ),
            "transport_attempts": sum(known_http_counts) if known_http_counts else None,
            "transport_retries": sum(known_retries) if known_retries else None,
            "transport_counts_complete": bool(attempts)
            and len(known_http_counts) == len(known_retries) == len(attempts),
            "total_tokens": sum(totals) if totals else None,
            "usage_complete": bool(coverage)
            and all(item and item["known"] == item["expected"] for item in coverage),
        },
    )
