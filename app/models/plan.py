from datetime import datetime, timedelta
from enum import StrEnum
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator


class QueryType(StrEnum):
    POLICY = "policy"
    DEADLINE = "deadline"
    HOWTO = "howto"
    DEFINITION = "definition"
    COMPARISON = "comparison"


class Classification(BaseModel):
    model_config = ConfigDict(
        extra="forbid", hide_input_in_errors=True, revalidate_instances="always"
    )

    query_type: QueryType


class SearchMode(StrEnum):
    SIMILARITY = "similarity"
    MMR = "mmr"
    HYBRID = "hybrid"


class PlanDecision(BaseModel):
    model_config = ConfigDict(
        extra="forbid", hide_input_in_errors=True, revalidate_instances="always"
    )

    doc_subset: list[Literal["asvs", "cheatsheets"]] = Field(min_length=1, max_length=2)
    top_k: int = Field(strict=True, ge=3, le=8)
    search_mode: SearchMode

    @field_validator("doc_subset")
    @classmethod
    def require_distinct_sources(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("Document sources must be distinct.")
        return value


class Plan(PlanDecision):
    query_type: QueryType
    created_at: AwareDatetime

    @field_validator("created_at", mode="before")
    @classmethod
    def require_timestamp(cls, value: object) -> object:
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                pass
        elif isinstance(value, datetime):
            return value
        raise ValueError("Creation time must be an ISO 8601 timestamp.")

    @field_validator("created_at")
    @classmethod
    def require_utc(cls, value: datetime) -> datetime:
        if value.utcoffset() != timedelta(0):
            raise ValueError("Creation time must be UTC.")
        return value
