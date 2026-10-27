"""Versioned O(1) cache invalidation and ZSET sliding-window rate limiter tests."""

from __future__ import annotations

import os
import sys
import uuid

import pytest

# Ensure backend and tests helpers are importable
sys.path.insert(0, os.path.abspath("backend"))
sys.path.insert(0, os.path.abspath("tests"))

import cache
import rate_limiter


def test_invalidate_tenant_cache_o1_and_cache_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """invalidate_tenant_cache uses O(1) INCR (no SCAN/DELETE) and respects CACHE_ENABLED=False and None client."""
    import fakeredis

    fake_r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(
        fake_r,
        "scan",
        lambda *a, **kw: pytest.fail("r.scan must never be called by invalidate_tenant_cache"),
    )
    monkeypatch.setattr(
        fake_r,
        "delete",
        lambda *a, **kw: pytest.fail("r.delete must never be called by invalidate_tenant_cache"),
    )
    monkeypatch.setattr(cache, "CACHE_ENABLED", True)
    monkeypatch.setattr(cache, "get_redis_client", lambda: fake_r)

    assert cache.read_tenant_cache_version_strict("t1") == 0
    v0_key = cache.build_cache_key("t1", "What is RAG?", ["docs"], cache_version=0)
    assert v0_key.startswith("rag_cache:t1:v0:")

    assert cache.set_cached_response("t1", "What is RAG?", ["docs"], {"answer": "v0"}) is True
    assert cache.set_cached_response("t2", "What is RAG?", ["docs"], {"answer": "other"}) is True
    assert cache.get_cached_response("t1", "What is RAG?", ["docs"]) == {"answer": "v0"}

    ver1 = cache.invalidate_tenant_cache("t1")
    assert ver1 == 1
    assert cache.read_tenant_cache_version_strict("t1") == 1
    assert fake_r.get(cache.get_cache_version_key("t1")) == "1"
    assert cache.get_cached_response("t1", "What is RAG?", ["docs"]) is None
    assert cache.get_cached_response("t2", "What is RAG?", ["docs"]) == {"answer": "other"}

    ver2 = cache.invalidate_tenant_cache("t1")
    assert ver2 == 2

    # Short-circuit when CACHE_ENABLED is False
    monkeypatch.setattr(cache, "CACHE_ENABLED", False)
    monkeypatch.setattr(
        cache,
        "get_redis_client",
        lambda: pytest.fail("get_redis_client must not be called when CACHE_ENABLED=False"),
    )
    assert cache.read_tenant_cache_version_strict("t1") is None
    assert cache.get_cached_response("t1", "What is RAG?", ["docs"]) is None
    assert cache.set_cached_response("t1", "What is RAG?", ["docs"], {"answer": "x"}) is False
    assert cache.invalidate_tenant_cache("t1") == 0

    # Safe no-op when Redis client is None (production outage)
    monkeypatch.setattr(cache, "CACHE_ENABLED", True)
    monkeypatch.setattr(cache, "get_redis_client", lambda: None)
    assert cache.read_tenant_cache_version_strict("t1") is None
    assert cache.get_cached_response("t1", "What is RAG?", ["docs"]) is None
    assert cache.set_cached_response("t1", "What is RAG?", ["docs"], {"answer": "x"}) is False
    assert cache.invalidate_tenant_cache("t1") == 0


def test_stale_query_writeback_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """set_cached_response rejects pre-invalidation writes when cache_version no longer matches current version."""
    import fakeredis

    fake_r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(cache, "CACHE_ENABLED", True)
    monkeypatch.setattr(cache, "get_redis_client", lambda: fake_r)

    tenant_id = "tenant_stale"
    ver_before = cache.read_tenant_cache_version_strict(tenant_id)
    assert ver_before == 0

    # Concurrent ingestion invalidates tenant cache before slow query writes back
    ver_after = cache.invalidate_tenant_cache(tenant_id)
    assert ver_after == 1

    wrote = cache.set_cached_response(
        tenant_id,
        "What is policy?",
        ["policies"],
        {"answer": "stale answer"},
        cache_version=ver_before,
    )
    assert wrote is False
    assert fake_r.get(cache.build_cache_key(tenant_id, "What is policy?", ["policies"], cache_version=0)) is None
    assert fake_r.get(cache.build_cache_key(tenant_id, "What is policy?", ["policies"], cache_version=1)) is None
    assert cache.get_cached_response(tenant_id, "What is policy?", ["policies"]) is None

    # Fresh write matching current version succeeds
    wrote_fresh = cache.set_cached_response(
        tenant_id,
        "What is policy?",
        ["policies"],
        {"answer": "fresh answer"},
        cache_version=ver_after,
    )
    assert wrote_fresh is True
    assert cache.get_cached_response(tenant_id, "What is policy?", ["policies"]) == {"answer": "fresh answer"}


def test_cache_version_read_error_fails_closed_and_explicit_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient Redis errors on version lookup fail closed (never fall back to v0), while explicit cache_version reads work."""
    import fakeredis
    import redis

    fake_r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(cache, "CACHE_ENABLED", True)
    monkeypatch.setattr(cache, "get_redis_client", lambda: fake_r)

    tenant_id = "tenant_fail_closed"
    question = "What is zero trust?"
    collections = ["security"]
    ver_key = cache.get_cache_version_key(tenant_id)
    v0_key = cache.build_cache_key(tenant_id, question, collections, cache_version=0)

    # Seed stale v0 entry while tenant has moved to v1
    assert cache.set_cached_response(tenant_id, question, collections, {"answer": "stale v0"}, cache_version=0) is True
    assert fake_r.get(v0_key) is not None
    assert cache.invalidate_tenant_cache(tenant_id) == 1
    assert cache.set_cached_response(tenant_id, question, collections, {"answer": "fresh v1"}, cache_version=1) is True

    # Explicit cache_version=1 reads v1 directly (even after further invalidation to v2)
    assert cache.invalidate_tenant_cache(tenant_id) == 2
    assert cache.get_cached_response(tenant_id, question, collections, cache_version=1) == {"answer": "fresh v1"}

    # Wrap r.get so ver_key lookup raises ConnectionError / TimeoutError while v0 data key still exists
    real_get = fake_r.get
    exc_to_raise: list[Exception] = [redis.ConnectionError("Transient connection drop")]

    def flaky_get(key: str):  # type: ignore[no-untyped-def]
        if key == ver_key:
            raise exc_to_raise[0]
        return real_get(key)

    monkeypatch.setattr(fake_r, "get", flaky_get)

    # 1. read_tenant_cache_version_strict and get_cached_response must fail closed (None), NOT serve stale v0 data
    assert cache.read_tenant_cache_version_strict(tenant_id) is None
    assert cache.get_cached_response(tenant_id, question, collections) is None

    exc_to_raise[0] = redis.TimeoutError("Socket timeout on version read")
    assert cache.read_tenant_cache_version_strict(tenant_id) is None
    assert cache.get_cached_response(tenant_id, question, collections) is None

    # 2. set_cached_response(..., cache_version=0) must fail closed (False), NOT write
    new_question = "New question during outage"
    new_v0_key = cache.build_cache_key(tenant_id, new_question, collections, cache_version=0)
    exc_to_raise[0] = redis.ConnectionError("Transient connection drop")
    assert (
        cache.set_cached_response(
            tenant_id,
            new_question,
            collections,
            {"answer": "should not write"},
            cache_version=0,
        )
        is False
    )
    assert real_get(new_v0_key) is None

    exc_to_raise[0] = redis.TimeoutError("Socket timeout on version read")
    assert (
        cache.set_cached_response(
            tenant_id,
            new_question,
            collections,
            {"answer": "should not write"},
            cache_version=0,
        )
        is False
    )
    assert real_get(new_v0_key) is None


def test_rate_limiter_sliding_window_prevents_boundary_burst_redis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ZSET sliding window rejects 2x burst across the 60s minute boundary (t=59.9s -> t=60.1s)."""
    import fakeredis
    from auth import TenantContext
    from fastapi import HTTPException

    fake_r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(rate_limiter, "get_redis_client", lambda: fake_r)

    now = [1200000.0 + 59.9]
    monkeypatch.setattr(rate_limiter.time, "time", lambda: now[0])

    key_id = f"sliding_redis_{uuid.uuid4().hex}"
    tenant = TenantContext(
        tenant_id="t_sliding",
        tenant_name="Sliding Redis",
        api_key_id=key_id,
        key_prefix="sk_live_slid",
        rate_limit_rpm=3,
    )

    assert rate_limiter.get_rate_limit_redis_key(key_id) == f"ratelimit:{key_id}"

    # Exhaust quota of 3 at t=59.9s
    for _ in range(3):
        rate_limiter.check_rate_limit(tenant)

    # Advance 0.2s across the 60s minute boundary (t=60.1s); sliding window must still block
    now[0] = 1200000.0 + 60.1
    with pytest.raises(HTTPException) as exc_info:
        rate_limiter.check_rate_limit(tenant)
    assert exc_info.value.status_code == 429
    assert exc_info.value.headers is not None
    assert exc_info.value.headers["Retry-After"] == "60"
    assert exc_info.value.headers["X-RateLimit-Limit"] == "3"
    assert exc_info.value.headers["X-RateLimit-Remaining"] == "0"

    # Advance past full 60s window from t=59.9s (t=119.9s -> cutoff=59.9s); quota opens again
    now[0] = 1200000.0 + 119.9
    res = rate_limiter.check_rate_limit(tenant)
    assert res.api_key_id == key_id


def test_rate_limiter_sliding_window_prevents_boundary_burst_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-memory deque fallback enforces identical 60s sliding window across minute boundaries."""
    from auth import TenantContext
    from fastapi import HTTPException

    monkeypatch.setattr(rate_limiter, "get_redis_client", lambda: None)

    now = [2400000.0 + 59.9]
    monkeypatch.setattr(rate_limiter.time, "time", lambda: now[0])

    key_id = f"sliding_mem_{uuid.uuid4().hex}"
    tenant = TenantContext(
        tenant_id="t_sliding_mem",
        tenant_name="Sliding Mem",
        api_key_id=key_id,
        key_prefix="sk_live_slm",
        rate_limit_rpm=2,
    )

    with rate_limiter._memory_lock:
        rate_limiter._memory_counters.clear()

    try:
        rate_limiter.check_rate_limit(tenant)
        rate_limiter.check_rate_limit(tenant)

        # Cross minute boundary (+0.2s): must still be blocked
        now[0] = 2400000.0 + 60.1
        with pytest.raises(HTTPException) as exc_info:
            rate_limiter.check_rate_limit(tenant)
        assert exc_info.value.status_code == 429
        assert exc_info.value.headers is not None
        assert exc_info.value.headers["Retry-After"] == "60"

        # Advance 60.0s from first requests -> expired
        now[0] = 2400000.0 + 119.9
        res = rate_limiter.check_rate_limit(tenant)
        assert res.api_key_id == key_id
    finally:
        with rate_limiter._memory_lock:
            rate_limiter._memory_counters.clear()


def test_rate_limiter_sliding_window_rejected_requests_do_not_consume_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rejected 429 requests must not occupy sliding-window slots in Redis or memory."""
    import fakeredis
    from auth import TenantContext
    from fastapi import HTTPException

    fake_r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(rate_limiter, "get_redis_client", lambda: fake_r)

    now = [3000010.0]
    monkeypatch.setattr(rate_limiter.time, "time", lambda: now[0])

    key_id = f"sliding_noreject_{uuid.uuid4().hex}"
    tenant = TenantContext(
        tenant_id="t_norej",
        tenant_name="No Reject Slot",
        api_key_id=key_id,
        key_prefix="sk_live_nrj",
        rate_limit_rpm=2,
    )

    # 2 allowed requests at t=10s
    rate_limiter.check_rate_limit(tenant)
    rate_limiter.check_rate_limit(tenant)

    # 3 rejected requests at t=20s (must not consume slots)
    now[0] = 3000020.0
    for _ in range(3):
        with pytest.raises(HTTPException) as exc_info:
            rate_limiter.check_rate_limit(tenant)
        assert exc_info.value.status_code == 429
        assert exc_info.value.headers is not None
        assert exc_info.value.headers["Retry-After"] == "50"

    assert fake_r.zcard(rate_limiter.get_rate_limit_redis_key(key_id)) == 2

    # At t=70.1s, the t=10s entries expire; full quota of 2 must be available
    now[0] = 3000070.1
    rate_limiter.check_rate_limit(tenant)
    rate_limiter.check_rate_limit(tenant)

    # Verify identical non-consumption in in-memory fallback
    monkeypatch.setattr(rate_limiter, "get_redis_client", lambda: None)
    with rate_limiter._memory_lock:
        rate_limiter._memory_counters.clear()
    try:
        now[0] = 3500010.0
        rate_limiter.check_rate_limit(tenant)
        rate_limiter.check_rate_limit(tenant)

        now[0] = 3500020.0
        with pytest.raises(HTTPException) as exc_info:
            rate_limiter.check_rate_limit(tenant)
        assert exc_info.value.status_code == 429
        assert exc_info.value.headers is not None
        assert exc_info.value.headers["Retry-After"] == "50"
        with rate_limiter._memory_lock:
            assert len(rate_limiter._memory_counters[key_id]) == 2

        now[0] = 3500070.1
        rate_limiter.check_rate_limit(tenant)
        rate_limiter.check_rate_limit(tenant)
    finally:
        with rate_limiter._memory_lock:
            rate_limiter._memory_counters.clear()


def test_rate_limiter_memory_counters_evict_expired_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expired keys are swept from _memory_counters so memory remains bounded across rotating keys."""
    from auth import TenantContext

    monkeypatch.setattr(rate_limiter, "get_redis_client", lambda: None)

    now = [4000000.0]
    monkeypatch.setattr(rate_limiter.time, "time", lambda: now[0])

    with rate_limiter._memory_lock:
        rate_limiter._memory_counters.clear()

    try:
        for i in range(10):
            t = TenantContext(
                tenant_id="t_evict",
                tenant_name="Evict Test",
                api_key_id=f"rotating_key_{i}",
                key_prefix="sk_live_rot",
                rate_limit_rpm=5,
            )
            rate_limiter.check_rate_limit(t)

        with rate_limiter._memory_lock:
            assert len(rate_limiter._memory_counters) == 10

        # Advance past 60s window and trigger check_rate_limit for a single active key
        now[0] = 4000061.0
        active = TenantContext(
            tenant_id="t_evict",
            tenant_name="Evict Test",
            api_key_id="active_key",
            key_prefix="sk_live_act",
            rate_limit_rpm=5,
        )
        rate_limiter.check_rate_limit(active)

        with rate_limiter._memory_lock:
            assert list(rate_limiter._memory_counters.keys()) == ["active_key"]
    finally:
        with rate_limiter._memory_lock:
            rate_limiter._memory_counters.clear()
