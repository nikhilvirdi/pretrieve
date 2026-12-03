from typing import Literal

from pydantic import BaseModel, Field

from app.lexical.models import Digest, PassageID, Span
from app.models.answer import SourceReference

type QueryOutcome = Literal["answered", "insufficient_evidence"]


class RetrievedPassage(SourceReference):
    chunk_id: PassageID
    source_revision: str
    source_url: str
    license: str
    source_span: Span
    context_tokens: int = Field(gt=0)


class StaticLatency(BaseModel):
    request_ms: float
    retrieval_ms: float
    generation_ms: float | None


class StaticQueryResponse(BaseModel):
    api_version: Literal["2"] = "2"
    answer: str
    outcome: QueryOutcome
    citations: tuple[str, ...]
    passages: tuple[RetrievedPassage, ...]
    index_version: Digest
    latency: StaticLatency


class QueryError(BaseModel):
    detail: str
    code: str
