import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
from time import perf_counter
from uuid import uuid4

from pydantic import ValidationError
from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.retry import Retry

from app.config import Settings
from app.models.plan import Plan, QueryType, SearchMode
from app.observability.historical import record_cache_lookup
from app.observability.tracing import observe
from app.planning.planner import decide_plan
from app.request_limits import bounded_timeout, check_deadline

LOGGER = logging.getLogger(__name__)
LOCK_LEASE_SECONDS = 120
LOCK_WAIT_SECONDS = 60

# Check lease ownership and publish a persistent plan in one Redis operation.
PUBLISH_PLAN = """
if redis.call('GET', KEYS[2]) ~= ARGV[1] then return -1 end
if redis.call('SET', KEYS[1], ARGV[2], 'NX') then return 1 end
return 0
"""


class PlanCacheError(RuntimeError):
    pass


class PlanCacheValidationError(PlanCacheError):
    pass


@cache
def _redis_client() -> Redis:
    return Redis.from_url(
        str(Settings().redis_url),
        socket_connect_timeout=2,
        socket_timeout=2,
        retry=Retry(NoBackoff(), 0),
    )


def _key(query_type: QueryType, namespace: str = "plan") -> str:
    if not isinstance(query_type, QueryType):
        raise ValueError("Expected a valid QueryType.")
    return f"{namespace}:{query_type.value}"


@contextmanager
def _redis_operation(query_type: QueryType, operation: str) -> Iterator[None]:
    check_deadline()
    try:
        yield
    except RedisError:
        LOGGER.warning(
            "plan_cache_redis_failed",
            extra={"query_type": query_type.value, "operation": operation},
        )
        raise PlanCacheError(
            f"Redis {operation} failed for {query_type.value}."
        ) from None


@contextmanager
def _fill_lock(
    client: Redis, query_type: QueryType, namespace: str = "plan"
) -> Iterator[str]:
    token = uuid4().hex
    with _redis_operation(query_type, "lock acquisition"):
        lock = client.lock(
            f"{_key(query_type, namespace)}:lock",
            timeout=LOCK_LEASE_SECONDS,
            blocking_timeout=bounded_timeout(LOCK_WAIT_SECONDS),
        )
        acquired = lock.acquire(token=token)
    if not acquired:
        LOGGER.warning(
            "plan_cache_lock_timeout", extra={"query_type": query_type.value}
        )
        raise PlanCacheError(f"Plan lock wait timed out for {query_type.value}.")
    try:
        yield token
    finally:
        try:
            lock.release()
        except RedisError:
            LOGGER.warning(
                "plan_cache_lock_release_failed", extra={"query_type": query_type.value}
            )


def _require_compatible(plan: Plan, query_type: QueryType) -> Plan:
    if plan.query_type is not query_type or plan.search_mode is SearchMode.HYBRID:
        LOGGER.warning(
            "plan_cache_invalid_plan", extra={"query_type": query_type.value}
        )
        raise PlanCacheValidationError(f"Incompatible plan for {query_type.value}.")
    return plan


def _read(client: Redis, query_type: QueryType, namespace: str = "plan") -> Plan | None:
    key = _key(query_type, namespace)
    started = perf_counter()
    outcome = "failure"
    plan = None
    try:
        with _redis_operation(query_type, "lookup"):
            raw = client.get(key)
        if raw is not None:
            try:
                plan = Plan.model_validate_json(raw)
            except ValidationError:
                pass
            if plan is None:
                LOGGER.warning(
                    "plan_cache_invalid_plan", extra={"query_type": query_type.value}
                )
                raise PlanCacheValidationError(
                    f"Invalid cached JSON for {query_type.value}."
                )
            _require_compatible(plan, query_type)
        outcome = "hit" if plan is not None else "miss"
    finally:
        duration_ms = (perf_counter() - started) * 1000
        record_cache_lookup(duration_ms, outcome)
    LOGGER.info(
        "plan_cache_lookup",
        extra={
            "query_type": query_type.value,
            "cache_hit": plan is not None,
            "duration_ms": duration_ms,
        },
    )
    return plan


def _validate_write(plan: Plan) -> Plan:
    try:
        return Plan.model_validate(plan)
    except ValidationError:
        LOGGER.warning("plan_cache_invalid_plan")
    raise PlanCacheValidationError("Invalid plan supplied for caching.")


def get_plan(query_type: QueryType) -> Plan | None:
    return _read(_redis_client(), query_type)


def set_plan(plan: Plan) -> None:
    plan = _validate_write(plan)
    query_type = plan.query_type
    _require_compatible(plan, query_type)
    with _redis_operation(query_type, "write"):
        if not _redis_client().set(_key(query_type), plan.model_dump_json()):
            raise PlanCacheError(
                f"Redis did not confirm the write for {query_type.value}."
            )


def get_or_create_plan(
    query_type: QueryType,
    query: str,
    *,
    namespace: str = "plan",
    planner: Callable[[QueryType, str], Plan] | None = None,
) -> tuple[Plan, bool]:
    key = _key(query_type, namespace)
    if not query.strip():
        raise ValueError("Query must contain non-whitespace text.")

    client = _redis_client()
    plan = _read(client, query_type, namespace)
    if plan is not None:
        return plan, True

    with _fill_lock(client, query_type, namespace) as token:
        plan = _read(client, query_type, namespace)
        if plan is not None:
            return plan, True

        with observe("planning"):
            plan = _require_compatible(
                _validate_write((planner or decide_plan)(query_type, query)), query_type
            )
        with _redis_operation(query_type, "write"):
            result = client.eval(
                PUBLISH_PLAN, 2, key, f"{key}:lock", token, plan.model_dump_json()
            )
        if result == 1:
            return plan, False
        if result == -1:
            LOGGER.warning(
                "plan_cache_lease_lost", extra={"query_type": query_type.value}
            )
            raise PlanCacheError(f"Plan creation lease expired for {query_type.value}.")

        existing = _read(client, query_type, namespace)
        if existing is not None:
            return existing, True
        raise PlanCacheError(f"Redis did not confirm the write for {query_type.value}.")


def invalidate_plan(query_type: QueryType | None = None) -> int:
    client = _redis_client()
    removed = 0
    for category in QueryType if query_type is None else (query_type,):
        key = _key(category)
        with _fill_lock(client, category), _redis_operation(category, "invalidation"):
            removed += client.delete(key)
    return removed
