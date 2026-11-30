from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Event, Lock
from traceback import format_exception
from unittest.mock import Mock

import pytest
from redis import Redis
from redis.exceptions import ConnectionError

from app.cache import plan_cache as cache
from app.models.plan import Plan, QueryType, SearchMode
from app.planning.planner import PlanningError


def plan_for(query_type: QueryType) -> Plan:
    return Plan(
        query_type=query_type,
        doc_subset=["asvs"],
        top_k=4,
        search_mode=SearchMode.SIMILARITY,
        created_at=datetime(2026, 11, 30, 12, 0, tzinfo=UTC),
    )


@pytest.fixture
def redis_state(monkeypatch: pytest.MonkeyPatch):
    state = {}
    gates = defaultdict(Lock)
    client = Mock(spec=Redis)
    client.get.side_effect = state.get

    def put(key, payload):
        state[key] = payload
        return True

    def publish(script, key_count, key, lock_key, token, payload):
        assert script == cache.PUBLISH_PLAN and key_count == 2
        if state.get(lock_key) != token:
            return -1
        if key in state:
            return 0
        put(key, payload)
        return 1

    def lock(key, **kwargs):
        gate = gates[key]
        handle = Mock()

        def acquire(token):
            if not gate.acquire(timeout=2):
                return False
            state[key] = token
            return True

        def release():
            state.pop(key, None)
            gate.release()

        handle.acquire.side_effect = acquire
        handle.release.side_effect = release
        return handle

    client.set.side_effect = put
    client.eval.side_effect = publish
    client.lock.side_effect = lock
    client.delete.side_effect = lambda key: int(state.pop(key, None) is not None)
    monkeypatch.setattr(cache, "_redis_client", lambda: client)
    return client, state


def test_cached_plan_bypasses_planner_and_keeps_original_timestamp(
    redis_state, monkeypatch
) -> None:
    client, state = redis_state
    planner = Mock()
    monkeypatch.setattr(cache, "decide_plan", planner)
    plan = plan_for(QueryType.POLICY)
    cache.set_plan(plan)

    first = cache.get_or_create_plan(
        QueryType.POLICY, "Are reset links required to expire?"
    )
    second = cache.get_or_create_plan(QueryType.POLICY, "Must admins use MFA?")

    assert first == second == (plan, True)
    assert Plan.model_validate_json(state["plan:policy"]).created_at == plan.created_at
    client.set.assert_called_once_with("plan:policy", plan.model_dump_json())
    client.lock.assert_not_called()
    planner.assert_not_called()


def test_cache_miss_stores_and_separates_every_query_type(
    redis_state, monkeypatch
) -> None:
    client, state = redis_state
    planner = Mock(side_effect=lambda category, _: plan_for(category))
    monkeypatch.setattr(cache, "decide_plan", planner)

    for category in QueryType:
        plan, cache_hit = cache.get_or_create_plan(category, "First question")
        assert not cache_hit and plan == plan_for(category)
        assert cache.get_or_create_plan(category, "Different question") == (plan, True)
        assert cache.get_plan(category) == plan

    assert set(state) == {f"plan:{category.value}" for category in QueryType}
    assert planner.call_count == client.eval.call_count == 5


@pytest.mark.parametrize(
    "payload",
    [
        "{bad",
        b"\xff",
        plan_for(QueryType.HOWTO).model_dump_json(),
        plan_for(QueryType.POLICY)
        .model_copy(update={"search_mode": SearchMode.HYBRID})
        .model_dump_json(),
    ],
)
def test_invalid_cached_values_fail_explicitly(
    redis_state, monkeypatch, payload
) -> None:
    client, state = redis_state
    state["plan:policy"] = payload
    planner = Mock()
    monkeypatch.setattr(cache, "decide_plan", planner)

    with pytest.raises(cache.PlanCacheValidationError, match="policy"):
        cache.get_or_create_plan(QueryType.POLICY, "Untrusted question")

    assert state["plan:policy"] == payload
    client.eval.assert_not_called()
    planner.assert_not_called()


def test_mutating_plan_cannot_bypass_validation(redis_state) -> None:
    client, _ = redis_state
    plan = plan_for(QueryType.POLICY)
    plan.doc_subset.append("asvs")
    with pytest.raises(cache.PlanCacheValidationError):
        cache.set_plan(plan)
    client.set.assert_not_called()


@pytest.mark.parametrize("operation", ["get", "eval"])
def test_redis_errors_are_explicit_and_redacted(
    redis_state, monkeypatch, caplog, operation
) -> None:
    client, state = redis_state
    getattr(client, operation).side_effect = ConnectionError("secret redis URL")
    monkeypatch.setattr(
        cache, "decide_plan", Mock(return_value=plan_for(QueryType.POLICY))
    )
    with pytest.raises(cache.PlanCacheError, match="Redis .+ failed") as error:
        cache.get_or_create_plan(QueryType.POLICY, "Question")
    assert not state
    assert (
        "secret redis URL" not in "".join(format_exception(error.value)) + caplog.text
    )


def test_planner_failure_releases_lock_without_storing(
    redis_state, monkeypatch
) -> None:
    client, state = redis_state
    planner = Mock(side_effect=PlanningError("provider failed"))
    monkeypatch.setattr(cache, "decide_plan", planner)

    with pytest.raises(PlanningError):
        cache.get_or_create_plan(QueryType.POLICY, "Question")

    assert not state
    client.eval.assert_not_called()
    client.set.assert_not_called()


def test_invalid_new_plan_is_never_published(redis_state, monkeypatch) -> None:
    client, state = redis_state
    monkeypatch.setattr(
        cache, "decide_plan", Mock(return_value=plan_for(QueryType.HOWTO))
    )
    with pytest.raises(cache.PlanCacheValidationError):
        cache.get_or_create_plan(QueryType.POLICY, "Question")
    assert not state
    client.eval.assert_not_called()


def test_invalidation_deletes_only_selected_pretrieve_keys(redis_state) -> None:
    client, state = redis_state
    for category in QueryType:
        cache.set_plan(plan_for(category))
    state["plan:other-app"] = "unrelated"
    state["other-app"] = "unrelated"

    assert cache.invalidate_plan(QueryType.HOWTO) == 1
    assert cache.get_plan(QueryType.HOWTO) is None
    assert cache.invalidate_plan() == 4
    assert set(state) == {"plan:other-app", "other-app"}
    assert {args.args[0] for args in client.delete.call_args_list} == {
        f"plan:{category.value}" for category in QueryType
    }


def test_lost_lease_prevents_stale_write(redis_state, monkeypatch) -> None:
    _, state = redis_state

    def planner(category, _):
        state.pop("plan:policy:lock")
        return plan_for(category)

    monkeypatch.setattr(cache, "decide_plan", planner)
    with pytest.raises(cache.PlanCacheError, match="lease expired"):
        cache.get_or_create_plan(QueryType.POLICY, "Question")
    assert not state


def test_concurrent_misses_share_one_planner_call(redis_state, monkeypatch) -> None:
    client, _ = redis_state
    entered, contender, complete = Event(), Event(), Event()
    original_lock = client.lock.side_effect

    def observe_lock(key, **kwargs):
        handle = original_lock(key, **kwargs)
        if client.lock.call_count == 2:
            contender.set()
        return handle

    def plan(category, _):
        entered.set()
        assert complete.wait(2)
        return plan_for(category)

    client.lock.side_effect = observe_lock
    planner = Mock(side_effect=plan)
    monkeypatch.setattr(cache, "decide_plan", planner)

    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(cache.get_or_create_plan, QueryType.POLICY, "First")
        assert entered.wait(2)
        waiter = pool.submit(cache.get_or_create_plan, QueryType.POLICY, "Second")
        try:
            assert contender.wait(2)
        finally:
            complete.set()

        assert owner.result(timeout=2) == (plan_for(QueryType.POLICY), False)
        assert waiter.result(timeout=2) == (plan_for(QueryType.POLICY), True)

    planner.assert_called_once_with(QueryType.POLICY, "First")
    assert client.eval.call_count == 1
