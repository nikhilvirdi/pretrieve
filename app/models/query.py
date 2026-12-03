from pydantic import BaseModel

from app.models.answer import MAX_QUESTION_LENGTH as MAX_QUESTION_LENGTH
from app.models.answer import QueryRequest as QueryRequest
from app.models.answer import SourceReference as SourceReference
from app.models.plan import Plan, QueryType


class QueryResponse(BaseModel):
    answer: str
    query_type: QueryType
    cache_hit: bool
    plan: Plan
    sources: list[SourceReference]
    latency_ms: float
