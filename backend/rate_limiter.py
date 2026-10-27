"""
Rate limiting via Redis ZSET sliding windows with bounded in-memory fallback.

Enforces per-key request quotas over a continuous 60-second sliding window
and emits HTTP 429 responses with Retry-After and X-RateLimit-* headers.
"""

import logging
import math
import threading
import time
import uuid
from collections import deque

from auth import TenantContext, get_current_tenant
from config import DEFAULT_RATE_LIMIT_RPM
from fastapi import Depends, HTTPException, status
from redis_client import get_redis_client

logger = logging.getLogger(__name__)

_WINDOW_SECONDS: float = 60.0
_REDIS_KEY_TTL_SECONDS: int = 65

# Thread-safe in-memory sliding-window fallback when Redis is unavailable or fails
_memory_counters: dict[str, deque[float]] = {}
_memory_lock = threading.Lock()


def get_rate_limit_redis_key(limiter_key: str) -> str:
    """Construct the Redis ZSET rate-limit key for a limiter token."""
    return f"ratelimit:{limiter_key}"


def check_rate_limit(
    tenant: TenantContext = Depends(get_current_tenant),
) -> TenantContext:
    """FastAPI dependency to enforce per-key RPM rate limits over a 60s sliding window.

    Raises:
        HTTPException(429): If the request count within the trailing 60 seconds exceeds quota.
    """
    limit = tenant.rate_limit_rpm
    if limit is None or limit <= 0:
        # Defensive fallback: prevent quota bypass via nonpositive numbers
        limit = DEFAULT_RATE_LIMIT_RPM
        tenant.rate_limit_rpm = DEFAULT_RATE_LIMIT_RPM

    now = time.time()
    cutoff = now - _WINDOW_SECONDS
    seconds_left = 1
    # Scope counters by unique api_key_id to prevent collision across keys sharing prefix
    limiter_key = tenant.api_key_id or tenant.key_prefix
    key = get_rate_limit_redis_key(limiter_key)

    client = get_redis_client()
    current_count: int | None = None

    if client is not None:
        try:
            member = f"{now:.6f}:{uuid.uuid4().hex[:8]}"
            pipe = client.pipeline()
            pipe.zremrangebyscore(key, "-inf", cutoff)
            pipe.zadd(key, {member: now})
            pipe.zcard(key)
            pipe.expire(key, _REDIS_KEY_TTL_SECONDS)
            results = pipe.execute()
            current_count = int(results[2])

            if current_count > limit:
                # Best-effort cleanup so rejected requests never occupy sliding-window slots
                try:
                    cleanup_pipe = client.pipeline()
                    cleanup_pipe.zrem(key, member)
                    cleanup_pipe.zrange(key, 0, 0, withscores=True)
                    cleanup_results = cleanup_pipe.execute()
                    oldest = cleanup_results[1]
                    if oldest:
                        oldest_ts = float(oldest[0][1])
                        seconds_left = max(1, math.ceil(_WINDOW_SECONDS - (now - oldest_ts)))
                except Exception:  # noqa: BLE001
                    seconds_left = 1
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Redis operation failed (%s); falling back to in-memory rate limiter.",
                e,
            )
            current_count = None

    if current_count is None:
        with _memory_lock:
            expired_keys = [
                k for k, timestamps in _memory_counters.items() if not timestamps or timestamps[-1] <= cutoff
            ]
            for k in expired_keys:
                del _memory_counters[k]

            dq = _memory_counters.get(limiter_key)
            if dq is None:
                dq = deque()
                _memory_counters[limiter_key] = dq

            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= limit:
                current_count = len(dq) + 1
                seconds_left = max(1, math.ceil(_WINDOW_SECONDS - (now - dq[0])))
            else:
                dq.append(now)
                current_count = len(dq)

    if current_count > limit:
        logger.warning(
            "Rate limit exceeded for tenant '%s' (key: %s) — count: %d, limit: %d rpm",
            tenant.tenant_name,
            tenant.key_prefix,
            current_count,
            limit,
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(f"Rate limit of {limit} requests per minute exceeded. Try again in {seconds_left} seconds."),
            headers={
                "Retry-After": str(seconds_left),
                "X-RateLimit-Limit": str(limit),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(int(now) + seconds_left),
            },
        )

    return tenant
