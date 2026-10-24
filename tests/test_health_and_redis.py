"""Redis cooldown reconnection and honest /health status endpoint tests."""

from __future__ import annotations

import inspect
import os
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

# Ensure backend and tests helpers are importable
sys.path.insert(0, os.path.abspath("backend"))
sys.path.insert(0, os.path.abspath("tests"))

import database
import main
import redis_client


def test_redis_client_cooldown_reconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-prod falls back to FakeRedis with state preserved and reconnects to real Redis after cooldown."""
    import fakeredis
    import redis

    fake_now = [1000.0]
    monkeypatch.setattr(redis_client, "ENV", "development")
    monkeypatch.setattr(redis_client.time, "monotonic", lambda: fake_now[0])

    attempts = 0
    should_succeed = False

    class FakeRealRedis:
        def ping(self) -> bool:
            return True

    def fake_from_url(url: str, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal attempts
        attempts += 1
        assert kwargs.get("socket_timeout") == 1.0
        assert kwargs.get("socket_connect_timeout") == 1.0
        if not should_succeed:
            raise redis.ConnectionError("Simulated Redis outage")
        return FakeRealRedis()

    monkeypatch.setattr(redis.Redis, "from_url", staticmethod(fake_from_url))

    redis_client.reset_redis_client()
    try:
        # 1. Initial connection fails -> FakeRedis fallback
        c1 = redis_client.get_redis_client()
        assert isinstance(c1, fakeredis.FakeRedis)
        assert redis_client.is_redis_fallback() is True
        assert attempts == 1

        # Store dev state in FakeRedis
        c1.set("dev:key", "preserved")

        # 2. Before 30s cooldown elapses -> does NOT retry, returns same FakeRedis
        fake_now[0] = 1029.0
        c2 = redis_client.get_redis_client()
        assert c2 is c1
        assert attempts == 1
        assert redis_client.is_redis_fallback() is True

        # 3. After 30s cooldown elapses, reconnect still fails -> preserves existing FakeRedis instance & state
        fake_now[0] = 1030.0
        c3 = redis_client.get_redis_client()
        assert c3 is c1
        assert c3.get("dev:key") == "preserved"
        assert attempts == 2
        assert redis_client.is_redis_fallback() is True

        # 4. Before next 30s cooldown elapses -> does NOT retry even if Redis came back
        should_succeed = True
        fake_now[0] = 1059.0
        c4 = redis_client.get_redis_client()
        assert c4 is c1
        assert attempts == 2

        # 5. Once cooldown elapses -> reconnects to real Redis and clears fallback flag
        fake_now[0] = 1060.0
        c5 = redis_client.get_redis_client()
        assert isinstance(c5, FakeRealRedis)
        assert attempts == 3
        assert redis_client.is_redis_fallback() is False

        # 6. Subsequent calls use cached real Redis without reconnecting
        fake_now[0] = 1200.0
        c6 = redis_client.get_redis_client()
        assert c6 is c5
        assert attempts == 3

        # 7. reset_redis_client clears client, fallback flag, and retry timestamp
        redis_client.reset_redis_client()
        assert redis_client._REDIS_CLIENT is None
        assert redis_client._IS_FALLBACK is False
        assert redis_client._LAST_RETRY_TS is None
        assert redis_client.is_redis_fallback() is True
    finally:
        redis_client.reset_redis_client()


def test_redis_client_cooldown_checks_timestamp_under_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cooldown timestamp reads and updates must occur strictly under _REDIS_LOCK."""
    import redis

    fake_now = [1000.0]
    observed: list[tuple[bool, bool, bool]] = []
    monkeypatch.setattr(redis_client, "ENV", "development")

    def checked_monotonic() -> float:
        observed.append(
            (
                redis_client._REDIS_LOCK.locked(),
                redis_client._IS_FALLBACK,
                redis_client._REDIS_CLIENT is not None,
            )
        )
        return fake_now[0]

    monkeypatch.setattr(redis_client.time, "monotonic", checked_monotonic)

    def failing_from_url(url: str, **kwargs):  # type: ignore[no-untyped-def]
        raise redis.ConnectionError("Simulated Redis outage")

    monkeypatch.setattr(redis.Redis, "from_url", staticmethod(failing_from_url))

    redis_client.reset_redis_client()
    try:
        c1 = redis_client.get_redis_client()
        assert c1 is not None
        assert observed == [
            (True, False, False),
            (True, True, True),
        ]

        fake_now[0] = 1010.0
        c2 = redis_client.get_redis_client()
        assert c2 is c1
        assert observed == [
            (True, False, False),
            (True, True, True),
            (True, True, True),
        ]
    finally:
        redis_client.reset_redis_client()


def test_redis_client_production_bans_fakeredis(monkeypatch: pytest.MonkeyPatch) -> None:
    """ENV=production must return None when Redis is unreachable and never import/return FakeRedis."""
    import redis

    fake_now = [500.0]
    monkeypatch.setattr(redis_client, "ENV", "production")
    monkeypatch.setattr(redis_client.time, "monotonic", lambda: fake_now[0])

    attempts = 0
    should_succeed = False

    class FakeRealRedis:
        def ping(self) -> bool:
            return True

    def fake_from_url(url: str, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal attempts
        attempts += 1
        if not should_succeed:
            raise redis.ConnectionError("Simulated prod Redis outage")
        return FakeRealRedis()

    monkeypatch.setattr(redis.Redis, "from_url", staticmethod(fake_from_url))

    redis_client.reset_redis_client()
    try:
        assert redis_client.get_redis_client() is None
        assert redis_client.is_redis_fallback() is True
        assert attempts == 1

        # Before cooldown elapses, returns None without retrying
        fake_now[0] = 515.0
        assert redis_client.get_redis_client() is None
        assert attempts == 1

        # After cooldown elapses and Redis recovers, returns real client
        should_succeed = True
        fake_now[0] = 530.0
        c = redis_client.get_redis_client()
        assert isinstance(c, FakeRealRedis)
        assert redis_client.is_redis_fallback() is False
        assert attempts == 2
    finally:
        redis_client.reset_redis_client()

    # Subprocess verification: in fresh production process, fakeredis is never imported
    env = os.environ.copy()
    env.update(
        {
            "ENV": "production",
            "AUTH_ENABLED": "true",
            "REDIS_URL": "redis://127.0.0.1:63999/0",
            "GEMINI_API_KEY": "test_mock_gemini_key",
            "BOOTSTRAP_API_KEY": "sk_prod_valid_high_entropy_key_1234567890",
        }
    )
    script = (
        "import sys; sys.path.insert(0, 'backend'); "
        "import redis_client; "
        "c = redis_client.get_redis_client(); "
        "assert c is None, f'Expected None, got {c!r}'; "
        "assert redis_client.is_redis_fallback() is True; "
        "assert 'fakeredis' not in sys.modules, 'fakeredis must not be imported in production'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_health_returns_200_when_all_dependencies_healthy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /health must return 200 and release its short-lived DB session when DB, real Redis, and Chroma are healthy."""
    import redis

    sig = inspect.signature(main.health)
    assert "db" not in sig.parameters

    class HealthyRealRedis:
        def ping(self) -> bool:
            return True

        def flushdb(self) -> bool:
            return True

    monkeypatch.setattr(redis.Redis, "from_url", staticmethod(lambda *a, **kw: HealthyRealRedis()))

    events: list[str] = []
    real_session_local = database.SessionLocal

    class SpySession:
        def __init__(self) -> None:
            self._inner = real_session_local()
            self.is_open = True
            events.append("open")

        def execute(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            return self._inner.execute(*args, **kwargs)

        def close(self) -> None:
            if self.is_open:
                self.is_open = False
                events.append("close")
            self._inner.close()

        def __enter__(self) -> SpySession:
            return self

        def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore[no-untyped-def]
            self.close()

    monkeypatch.setattr(main, "SessionLocal", SpySession)

    redis_client.reset_redis_client()
    try:
        res = TestClient(main.app).get("/health")
        assert res.status_code == 200
        assert res.json() == {
            "status": "ok",
            "database": True,
            "cache": True,
            "chromadb": True,
        }
        assert events == ["open", "close"]
    finally:
        redis_client.reset_redis_client()


def test_health_returns_503_on_fallback_redis_db_or_chroma_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /health must return 503 degraded when Redis is on FakeRedis/None, DB fails, or ChromaDB fails."""
    import redis

    client = TestClient(main.app)

    # 1. FakeRedis fallback in development -> 503
    monkeypatch.setattr(redis_client, "ENV", "development")
    monkeypatch.setattr(
        redis.Redis,
        "from_url",
        staticmethod(lambda *a, **kw: (_ for _ in ()).throw(redis.ConnectionError("down"))),
    )
    redis_client.reset_redis_client()
    try:
        res_fake = client.get("/health")
        assert res_fake.status_code == 503
        assert res_fake.json() == {
            "status": "degraded",
            "database": True,
            "cache": False,
            "chromadb": True,
        }
    finally:
        redis_client.reset_redis_client()

    # 2. Disconnected Redis (None) in production -> 503
    monkeypatch.setattr(redis_client, "ENV", "production")
    redis_client.reset_redis_client()
    try:
        res_prod = client.get("/health")
        assert res_prod.status_code == 503
        assert res_prod.json() == {
            "status": "degraded",
            "database": True,
            "cache": False,
            "chromadb": True,
        }
    finally:
        redis_client.reset_redis_client()

    # Restore healthy real Redis for DB and Chroma failure checks
    class HealthyRealRedis:
        def ping(self) -> bool:
            return True

        def flushdb(self) -> bool:
            return True

    monkeypatch.setattr(redis_client, "ENV", "development")
    monkeypatch.setattr(redis.Redis, "from_url", staticmethod(lambda *a, **kw: HealthyRealRedis()))
    redis_client.reset_redis_client()
    try:
        # 3. DB failure -> 503
        def broken_session():  # type: ignore[no-untyped-def]
            raise RuntimeError("DB unreachable")

        with monkeypatch.context() as m:
            m.setattr(main, "SessionLocal", broken_session)
            res_db = client.get("/health")
            assert res_db.status_code == 503
            assert res_db.json() == {
                "status": "degraded",
                "database": False,
                "cache": True,
                "chromadb": True,
            }

        # 4. ChromaDB failure -> 503
        def broken_chroma():  # type: ignore[no-untyped-def]
            raise RuntimeError("ChromaDB unreachable")

        with monkeypatch.context() as m:
            m.setattr(main, "get_chroma_client", broken_chroma)
            res_chroma = client.get("/health")
            assert res_chroma.status_code == 503
            assert res_chroma.json() == {
                "status": "degraded",
                "database": True,
                "cache": True,
                "chromadb": False,
            }
    finally:
        redis_client.reset_redis_client()
