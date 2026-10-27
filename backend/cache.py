"""
Redis query-response caching layer.

The fastest vector search and LLM generation is the one you never execute.
"""

import hashlib
import json
import logging
import re
from typing import Any

import redis
from config import CACHE_ENABLED, CACHE_TTL_SECONDS, WEB_SEARCH_PROVIDER
from redis_client import get_redis_client

logger = logging.getLogger(__name__)


def normalize_question(question: str) -> str:
    """
    Normalize question text for deterministic cache key hashing:
    - Lowercase text and collapse consecutive whitespace.
    - Strip trailing sentence punctuation (?, !, .) while preserving internal technical punctuation (e.g. C++, C#, TCP/IP, node.js).
    """
    q = question.strip().lower()
    # Strip terminal sentence punctuation only (trailing ?, !, ., ;, :, quotes)
    q = re.sub(r"[\?\!\.\,\;\:\'\"]+$", "", q).strip()
    # Collapse multiple whitespace characters into single space
    q = re.sub(r"\s+", " ", q)
    return q


def get_cache_version_key(tenant_id: str) -> str:
    """Return the Redis key storing the monotonic cache version counter for a tenant."""
    return f"rag_cache:ver:{tenant_id}"


def _read_cache_version_strict(r: redis.Redis, tenant_id: str) -> int:
    """Read the tenant's cache version counter via an existing Redis client, propagating errors."""
    raw_ver = r.get(get_cache_version_key(tenant_id))
    if raw_ver is None:
        return 0
    if isinstance(raw_ver, (int, str, bytes)):
        return int(raw_ver)
    raise ValueError(f"Unexpected cache version type: {type(raw_ver).__name__}")


def read_tenant_cache_version_strict(tenant_id: str) -> int | None:
    """Read the tenant's cache version counter, returning None when disabled, unavailable, or on Redis error."""
    if not CACHE_ENABLED:
        return None

    try:
        r = get_redis_client()
        if r is None:
            return None
        return _read_cache_version_strict(r, tenant_id)
    except Exception as e:  # noqa: BLE001 — fail-open cache boundary
        logger.warning("Cache version lookup error for tenant '%s': %s", tenant_id, e)
        return None


def build_cache_key(
    tenant_id: str,
    question: str,
    collection_names: list[str],
    filters: dict[str, Any] | None = None,
    enable_rerank: bool = True,
    enable_web_fallback: bool = False,
    web_provider: str | None = None,
    cache_version: int = 0,
) -> str:
    """
    Generate a deterministic, tenant-isolated, versioned cache key.

    Format:
      rag_cache:{tenant_id}:v{cache_version}:{32_char_sha256_hash}

    Guarantees that different tenants, cache epochs, execution options,
    fallback modes, or search providers never share cache entries inappropriately.
    """
    norm_q = normalize_question(question)
    sorted_colls = ",".join(sorted(collection_names))
    filter_repr = json.dumps(filters, sort_keys=True) if filters else "{}"
    prov = (web_provider or WEB_SEARCH_PROVIDER).strip().lower()

    payload = f"{norm_q}|{sorted_colls}|{filter_repr}|{enable_rerank}|{enable_web_fallback}|{prov}"
    payload_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    return f"rag_cache:{tenant_id}:v{cache_version}:{payload_hash}"


def get_cached_response(
    tenant_id: str,
    question: str,
    collection_names: list[str],
    filters: dict[str, Any] | None = None,
    enable_rerank: bool = True,
    enable_web_fallback: bool = False,
    web_provider: str | None = None,
    cache_version: int | None = None,
) -> dict[str, Any] | None:
    """
    Retrieve cached query response from Redis.
    Returns None on cache miss, Redis unavailability, or when caching is disabled.
    """
    if not CACHE_ENABLED:
        return None

    try:
        r = get_redis_client()
        if r is None:
            return None
        ver = cache_version if cache_version is not None else _read_cache_version_strict(r, tenant_id)
        key = build_cache_key(
            tenant_id,
            question,
            collection_names,
            filters,
            enable_rerank,
            enable_web_fallback,
            web_provider,
            cache_version=ver,
        )
        raw_val = r.get(key)
        if raw_val and isinstance(raw_val, (str, bytes)):
            data: dict[str, Any] = json.loads(raw_val)
            logger.info("Cache HIT for tenant '%s' key '%s'", tenant_id, key)
            return data
        return None
    except Exception as e:  # noqa: BLE001 — fail-open cache boundary
        logger.warning("Cache lookup error for tenant '%s': %s", tenant_id, e)
        return None


def set_cached_response(
    tenant_id: str,
    question: str,
    collection_names: list[str],
    response_data: dict[str, Any],
    filters: dict[str, Any] | None = None,
    enable_rerank: bool = True,
    enable_web_fallback: bool = False,
    web_provider: str | None = None,
    ttl_seconds: int = CACHE_TTL_SECONDS,
    cache_version: int | None = None,
) -> bool:
    """
    Store query response in Redis with TTL, rejecting stale pre-invalidation writebacks.
    """
    if not CACHE_ENABLED:
        return False

    try:
        r = get_redis_client()
        if r is None:
            return False
        current_ver = _read_cache_version_strict(r, tenant_id)
        if cache_version is not None and current_ver != cache_version:
            logger.info(
                "Skipping stale cache writeback for tenant '%s' (expected v%d, current v%d)",
                tenant_id,
                cache_version,
                current_ver,
            )
            return False
        ver = cache_version if cache_version is not None else current_ver
        key = build_cache_key(
            tenant_id,
            question,
            collection_names,
            filters,
            enable_rerank,
            enable_web_fallback,
            web_provider,
            cache_version=ver,
        )
        payload = json.dumps(response_data)
        r.set(key, payload, ex=ttl_seconds)
        logger.debug(
            "Cache stored for tenant '%s' key '%s' (TTL: %ds)",
            tenant_id,
            key,
            ttl_seconds,
        )
        return True
    except Exception as e:  # noqa: BLE001 — fail-open cache boundary
        logger.warning("Cache write error for tenant '%s': %s", tenant_id, e)
        return False


def invalidate_tenant_cache(tenant_id: str) -> int:
    """
    Invalidate all cached queries belonging to a specific tenant in O(1) via version INCR.
    Called on new document ingestion or collection reset.
    """
    if not CACHE_ENABLED:
        return 0

    try:
        r = get_redis_client()
        if r is None:
            return 0
        raw_new_ver = r.incr(get_cache_version_key(tenant_id))
        if not isinstance(raw_new_ver, (int, str, bytes)):
            return 0
        new_ver = int(raw_new_ver)
        logger.info("Invalidated cache for tenant '%s' (version -> %d)", tenant_id, new_ver)
        return new_ver
    except Exception as e:  # noqa: BLE001 — fail-open cache boundary
        logger.warning("Cache invalidation error for tenant '%s': %s", tenant_id, e)
        return 0
