"""
Centralized Redis client singleton with graceful fallback to FakeRedis.
Used across cache.py, rate_limiter.py, and health checks.
"""

import logging
import threading
import time

import redis
from config import ENV, REDIS_URL

logger = logging.getLogger(__name__)

_REDIS_CLIENT: redis.Redis | None = None
_IS_FALLBACK: bool = False
_LAST_RETRY_TS: float | None = None
_RETRY_COOLDOWN_SECONDS: float = 30.0
_REDIS_LOCK = threading.Lock()


def is_redis_fallback() -> bool:
    """Return True when operating on FakeRedis fallback or disconnected from real Redis."""
    with _REDIS_LOCK:
        return _IS_FALLBACK or _REDIS_CLIENT is None


def get_redis_client() -> redis.Redis | None:
    """
    Return active Redis client singleton with cooldown-gated reconnection.

    In production (`ENV == "production"`), returns `None` when Redis is unreachable
    (never imports or instantiates FakeRedis). In non-production environments, falls
    back to FakeRedis (preserving existing fallback state across failed reconnects)
    and retries real Redis once `_RETRY_COOLDOWN_SECONDS` elapses.
    """
    global _REDIS_CLIENT, _IS_FALLBACK, _LAST_RETRY_TS
    if _REDIS_CLIENT is not None and not _IS_FALLBACK:
        return _REDIS_CLIENT

    with _REDIS_LOCK:
        if _REDIS_CLIENT is not None and not _IS_FALLBACK:
            return _REDIS_CLIENT

        now = time.monotonic()
        if _LAST_RETRY_TS is not None and (now - _LAST_RETRY_TS) < _RETRY_COOLDOWN_SECONDS:
            return _REDIS_CLIENT

        try:
            client = redis.Redis.from_url(
                REDIS_URL,
                decode_responses=True,
                socket_timeout=1.0,
                socket_connect_timeout=1.0,
            )
            client.ping()
            logger.info("Connected to Redis server at %s", REDIS_URL)
            _REDIS_CLIENT = client
            _IS_FALLBACK = False
            _LAST_RETRY_TS = time.monotonic()
            return _REDIS_CLIENT
        except (redis.RedisError, OSError, ValueError) as e:
            _IS_FALLBACK = True
            if ENV == "production":
                logger.warning(
                    "Redis server unreachable at %s (%s) in production; returning None (FakeRedis disabled).",
                    REDIS_URL,
                    e,
                )
                _REDIS_CLIENT = None
                _LAST_RETRY_TS = time.monotonic()
                return None

            if _REDIS_CLIENT is None:
                logger.warning(
                    "Redis server unreachable at %s (%s). Falling back to FakeRedis in-memory store.",
                    REDIS_URL,
                    e,
                )
                import fakeredis

                _REDIS_CLIENT = fakeredis.FakeRedis(decode_responses=True)
            else:
                logger.warning(
                    "Redis reconnect attempt to %s failed (%s); retaining existing FakeRedis store.",
                    REDIS_URL,
                    e,
                )
            _LAST_RETRY_TS = time.monotonic()
            return _REDIS_CLIENT


def reset_redis_client() -> None:
    """Reset the singleton instance, fallback flag, and retry timestamp."""
    global _REDIS_CLIENT, _IS_FALLBACK, _LAST_RETRY_TS
    with _REDIS_LOCK:
        _REDIS_CLIENT = None
        _IS_FALLBACK = False
        _LAST_RETRY_TS = None
