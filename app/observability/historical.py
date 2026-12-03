"""Metadata-only export for original benchmark stages."""

from functools import partial

from app.observability.privacy import (
    ATTRIBUTES,
    FAILURES,
    JSON_ATTRIBUTES,
    METADATA,
    PREFIX,
    SPAN_NAMES,
    sanitize_span,
)
from app.observability.tracing import create_client as create_serving_client
from app.observability.tracing import current_observation

STAGES = SPAN_NAMES | {"classification", "planning", "plan_cache"}
LEGACY_FAILURES = FAILURES | {
    "QueryTooLongError",
    "ClassificationError",
    "PlanningError",
    "GenerationError",
    "RetrievalError",
    "PlanCacheError",
    "PlanCacheValidationError",
}
sanitize_historical = partial(
    sanitize_span,
    names=STAGES,
    plain=ATTRIBUTES | {f"{PREFIX}status_message": LEGACY_FAILURES},
    encoded=JSON_ATTRIBUTES
    | {
        f"{METADATA}{key}": value
        for key, value in {
            "query_type": frozenset(
                {"policy", "deadline", "howto", "definition", "comparison"}
            ),
            "doc_subset": (frozenset({"asvs", "cheatsheets"}),),
            "search_mode": frozenset({"similarity", "mmr"}),
            "operation": frozenset({"classification", "planning", "generation"}),
            "failed_stage": STAGES | {"validation"},
            "failure_category": LEGACY_FAILURES,
            "lookups": (
                {"latency_ms": float, "outcome": frozenset({"hit", "miss", "failure"})},
            ),
            "cache_hit": bool,
            "top_k": int,
            "lookup_ms": float,
        }.items()
    },
)
create_client = partial(create_serving_client, sanitizer=sanitize_historical)


def record_cache_lookup(duration_ms: float, outcome: str) -> None:
    if (cache := current_observation()) is not None:
        cache.metadata.setdefault("lookups", []).append(
            {"latency_ms": round(duration_ms, 2), "outcome": outcome}
        )
        cache.metadata["lookup_ms"] = round(
            cache.metadata.get("lookup_ms", 0) + duration_ms, 2
        )
