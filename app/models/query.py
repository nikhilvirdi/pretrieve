from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.plan import Plan, QueryType

MAX_QUESTION_LENGTH = 1000


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)

    @field_validator("question")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must contain non-whitespace text.")
        return value


class SourceReference(BaseModel):
    citation_id: str
    source: Literal["asvs", "cheatsheets"]
    file: str = Field(min_length=1)
    section_title: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)


class QueryResponse(BaseModel):
    answer: str
    query_type: QueryType
    cache_hit: bool
    plan: Plan
    sources: list[SourceReference]
    latency_ms: float
