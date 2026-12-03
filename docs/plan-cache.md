## Historical retrieval planner and plan cache

The interfaces below belong to the original retrieval-planning architecture. See the [research environment](research-environment.md) to run them with the historical Redis and Qdrant services.

Call `get_or_create_plan` with a validated `QueryType` and the query.

```python
from app.cache.plan_cache import get_or_create_plan
from app.models.plan import QueryType

plan, cache_hit = get_or_create_plan(
    QueryType.POLICY, "Are admin accounts required to use MFA?"
)
```

Redis stores one JSON plan per type under `plan:policy`, `plan:deadline`, `plan:howto`, `plan:definition`, and `plan:comparison`. A hit returns the stored plan with its original UTC creation time and skips the planner. A miss asks the planner for a reusable decision, adds the classified type and UTC creation time, then stores the validated result without an expiration.

The planner uses native structured output for document sources, an integer `top_k` from 3 through 8, and either `similarity` or `mmr`. The schema retains the `hybrid` enum value for future support. The planner and cache reject it until retrieval supports that mode.

### Configuration

- `REDIS_URL` selects the Redis database. The default is `redis://localhost:6379`.
- The planner uses `GEMINI_API_KEY` for Gemini and falls back to Groq when `GROQ_API_KEY` and a supported `GROQ_MODEL` are configured.
- Set `PLANNER_GROQ_ONLY=true` for the planner process when Gemini's quota is exhausted. The flag applies to planning. Classification uses its normal provider order.

The process reuses a Redis client with two-second connection and operation timeouts. Each category has a 120-second temporary fill lease. Contenders wait up to 60 seconds and check for an existing plan after acquiring the lock. Redis checks lease ownership and publishes only if the plan key is absent, in a single operation. An expired owner cannot publish a stale result.

Invalid JSON, wrong query types, and unsupported search modes raise `PlanCacheValidationError`. Invalidate the affected key to recover. Redis failures raise `PlanCacheError`. A failed planner call leaves the plan key empty.

### Invalidation

From the repository root, invalidate one plan by passing its query type. The return value is the number of removed keys.

```bash
uv run --locked --group research python -c "from app.cache.plan_cache import invalidate_plan; from app.models.plan import QueryType; print(invalidate_plan(QueryType.POLICY))"
```

Omit the type to remove all five Pretrieve plan keys from the configured Redis database.

```bash
uv run --locked --group research python -c "from app.cache.plan_cache import invalidate_plan; print(invalidate_plan())"
```

The next query for a removed type generates a fresh plan. Invalidation coordinates with any in-progress fill for that type.

