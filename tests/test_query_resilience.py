"""Chroma filter hardening, degraded LLM fallback guards, and /query session lifecycle tests."""

from __future__ import annotations

import inspect
import os
import sys
import uuid
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

# Ensure backend and tests helpers are importable
sys.path.insert(0, os.path.abspath("backend"))
sys.path.insert(0, os.path.abspath("tests"))

import auth
import cache
import config
import database
import main
from helpers import create_key_for_tenant
from models import QueryLog


def test_generator_429_degraded_answer_not_cached_and_jitter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """generator.generate_answer returns (answer, is_degraded) with jittered backoff, and POST /query skips caching degraded 429 answers."""
    import fakeredis
    import generator

    # 1. Unit-level: success -> (text, False); empty context -> (msg, False)
    assert generator.generate_answer("q?", []) == (
        "No relevant content was found in the sources for this question.",
        False,
    )

    class _FakeResp:
        text = "Synthesized OK [1]"

    class _FakeModelsOk:
        def generate_content(self, **kwargs):  # type: ignore[no-untyped-def]
            return _FakeResp()

    class _FakeClientOk:
        models = _FakeModelsOk()

    monkeypatch.setattr(generator, "_get_client", lambda: _FakeClientOk())
    sample_ctx = [{"content": "Important technical fact about CiteBase.", "source": "doc.pdf", "page": 1}]
    assert generator.generate_answer("q?", sample_ctx) == ("Synthesized OK [1]", False)

    # 2. Unit-level: 429 RESOURCE_EXHAUSTED retries with jittered backoff and returns (fallback, True)
    sleep_calls: list[float] = []
    monkeypatch.setattr(generator.time, "sleep", lambda s: sleep_calls.append(s))
    monkeypatch.setattr(generator.random, "uniform", lambda a, b: 0.25)

    class _FakeModels429:
        def generate_content(self, **kwargs):  # type: ignore[no-untyped-def]
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")

    class _FakeClient429:
        models = _FakeModels429()

    monkeypatch.setattr(generator, "_get_client", lambda: _FakeClient429())
    ans_429, is_degraded = generator.generate_answer("q?", sample_ctx)
    assert is_degraded is True
    assert ans_429 == "Grounded response: Important technical fact about CiteBase. [1]"
    # attempt 1 -> 1*1.5 + 0.25 = 1.75; attempt 2 -> 2*1.5 + 0.25 = 3.25
    assert sleep_calls == [1.75, 3.25]

    # 3. API-level: POST /query must NOT cache degraded 429 fallback responses
    fake_r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(cache, "CACHE_ENABLED", True)
    monkeypatch.setattr(cache, "get_redis_client", lambda: fake_r)
    monkeypatch.setattr(main, "generate_answer", generator.generate_answer)
    monkeypatch.setattr(
        main,
        "retrieve_context",
        lambda *args, **kwargs: [
            {
                "content": "Degraded fallback context snippet.",
                "source": "doc.pdf",
                "page": 1,
                "score": 0.1,
                "rerank_score": 5.0,
                "collection_name": "c",
            }
        ],
    )

    set_calls: list[dict[str, object]] = []
    orig_set_cache = main.set_cached_response

    def _spy_set_cache(**kwargs):  # type: ignore[no-untyped-def]
        set_calls.append(kwargs)
        return orig_set_cache(**kwargs)

    monkeypatch.setattr(main, "set_cached_response", _spy_set_cache)

    suffix = uuid.uuid4().hex[:8]
    _, raw_key = create_key_for_tenant(tenant_name=f"degraded_org_{suffix}", is_admin=False)
    client = TestClient(main.app)
    res = client.post(
        "/query",
        headers={"X-API-Key": raw_key},
        json={"question": "What happened?", "collection_name": f"coll_{suffix}", "enable_web_fallback": False},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["answer"] == "Grounded response: Degraded fallback context snippet. [1]"
    assert body["cached"] is False
    assert set_calls == []
    assert fake_r.keys("rag_cache:*") == []


def test_empty_web_fallback_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    """When web fallback triggers (trigger_fallback=True) but search_web returns [], POST /query must not cache the result."""
    import fakeredis

    fake_r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(cache, "CACHE_ENABLED", True)
    monkeypatch.setattr(cache, "get_redis_client", lambda: fake_r)

    monkeypatch.setattr(main, "retrieve_context", lambda *args, **kwargs: [])
    monkeypatch.setattr(main, "search_web", lambda **kwargs: [])
    monkeypatch.setattr(
        main,
        "generate_answer",
        lambda q, ctx: ("No relevant content was found in the sources for this question.", False),
    )

    set_calls: list[dict[str, object]] = []
    orig_set_cache = main.set_cached_response

    def _spy_set_cache(**kwargs):  # type: ignore[no-untyped-def]
        set_calls.append(kwargs)
        return orig_set_cache(**kwargs)

    monkeypatch.setattr(main, "set_cached_response", _spy_set_cache)

    suffix = uuid.uuid4().hex[:8]
    _, raw_key = create_key_for_tenant(tenant_name=f"empty_web_org_{suffix}", is_admin=False)
    client = TestClient(main.app)
    res = client.post(
        "/query",
        headers={"X-API-Key": raw_key},
        json={
            "question": "Latest unknown topic?",
            "collection_name": f"coll_{suffix}",
            "enable_web_fallback": True,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["fallback_triggered"] is False
    assert body["cached"] is False
    assert set_calls == []
    assert fake_r.keys("rag_cache:*") == []


def test_tenant_id_filter_rejected_400_and_multikey_and_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disallowed tenant_id / $ / non-scalar filters return HTTP 400; multi-key filters normalize to $and for Chroma and stay flat for BM25."""
    import retriever

    assert retriever.validate_and_normalize_chroma_filters(None) is None
    assert retriever.validate_and_normalize_chroma_filters({}) is None
    assert retriever.validate_and_normalize_chroma_filters({"category": "telecom"}) == {"category": "telecom"}
    normalized = retriever.validate_and_normalize_chroma_filters({"category": "telecom", "page": 2})
    assert normalized == {"$and": [{"category": "telecom"}, {"page": 2}]}

    for bad_filter in (
        {"tenant_id": "victim_tenant"},
        {"$or": [{"source": "a.pdf"}]},
        {"$and": [{"category": "telecom"}]},
        {"source": ["a.pdf", "b.pdf"]},
        {"page": {"gt": 1}},
        {"unknown_key": "val"},
    ):
        with pytest.raises(ValueError):
            retriever.validate_and_normalize_chroma_filters(bad_filter)

    # API-level 400 checks
    suffix = uuid.uuid4().hex[:8]
    _, raw_key = create_key_for_tenant(tenant_name=f"filter_org_{suffix}", is_admin=False)
    client = TestClient(main.app)
    headers = {"X-API-Key": raw_key}

    for payload_filter in (
        {"tenant_id": "other_tenant"},
        {"$where": "true"},
        {"source": {"bad": "nested"}},
    ):
        res_400 = client.post(
            "/query",
            headers=headers,
            json={
                "question": "What is in this document?",
                "collection_name": f"coll_{suffix}",
                "filters": payload_filter,
            },
        )
        assert res_400.status_code == 400

    # Multi-key filter passes validation and sends $and to Chroma while flat dict goes to BM25
    captured_chroma_kwargs: list[dict[str, object]] = []
    captured_bm25_filters: list[object] = []

    class _FakeDoc:
        page_content = "Filtered multi-key content."
        metadata: ClassVar[dict[str, object]] = {
            "source": "doc.pdf",
            "page": 2,
            "category": "telecom",
            "doc_title": "Doc",
            "section": "S1",
            "breadcrumb": "S1",
            "chunk_id": "c1",
        }

    class _FakeChroma:
        def __init__(self, **kwargs):  # type: ignore[no-untyped-def]
            pass

        def similarity_search_with_score(self, query: str, **kwargs):  # type: ignore[no-untyped-def]
            captured_chroma_kwargs.append(kwargs)
            return [(_FakeDoc(), 0.1)]

    class _FakeClient:
        def get_collection(self, name: str):  # type: ignore[no-untyped-def]
            return object()

        def list_collections(self):  # type: ignore[no-untyped-def]
            raise AssertionError("list_collections must not be called in retrieve_context")

    monkeypatch.setattr(retriever, "get_embeddings", lambda: object())
    monkeypatch.setattr(retriever, "get_chroma_client", lambda: _FakeClient())
    monkeypatch.setattr(retriever, "Chroma", _FakeChroma)

    def _fake_search_bm25(query: str, collection_name: str, top_k: int = 20, filters=None):  # type: ignore[no-untyped-def]
        captured_bm25_filters.append(filters)
        return []

    monkeypatch.setattr(retriever, "search_bm25", _fake_search_bm25)

    # Bypass collection ownership lookup for this unit+endpoint filter test
    monkeypatch.setattr(
        main,
        "resolve_owned_collection",
        lambda **kwargs: ("phys_coll", main.ResourceOwnership.OWNED),
    )
    monkeypatch.setattr(
        main,
        "get_chroma_client",
        lambda: type("C", (), {"list_collections": staticmethod(list)})(),
    )

    res_ok = client.post(
        "/query",
        headers=headers,
        json={
            "question": "Multi-key filter query?",
            "collection_name": f"coll_{suffix}",
            "filters": {"category": "telecom", "page": 2},
            "enable_rerank": False,
            "enable_web_fallback": False,
        },
    )
    assert res_ok.status_code == 200
    assert len(captured_chroma_kwargs) == 1
    assert captured_chroma_kwargs[0]["filter"] == {"$and": [{"category": "telecom"}, {"page": 2}]}
    assert captured_bm25_filters == [{"category": "telecom", "page": 2}]


def test_retrieve_context_uses_get_collection_not_list_collections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """retrieve_context must probe collection existence via get_collection(coll) rather than list_collections()."""
    import retriever

    get_calls: list[str] = []

    class _FakeClientMissing:
        def get_collection(self, name: str):  # type: ignore[no-untyped-def]
            get_calls.append(name)
            raise ValueError(f"Collection {name} does not exist")

        def list_collections(self):  # type: ignore[no-untyped-def]
            raise AssertionError("list_collections must not be called in retrieve_context")

    monkeypatch.setattr(retriever, "get_embeddings", lambda: object())
    monkeypatch.setattr(retriever, "get_chroma_client", lambda: _FakeClientMissing())
    monkeypatch.setattr(retriever, "search_bm25", lambda **kwargs: [])

    res = retriever.retrieve_context("test query", "missing_coll", enable_rerank=False)
    assert res == []
    assert get_calls == ["missing_coll"]


def test_retrieve_context_logs_warning_on_chroma_transport_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """retrieve_context must log WARNING (not missing-collection INFO) on Chroma transport/storage errors."""
    import logging

    import retriever

    class BrokenChromaClient:
        def get_collection(self, name: str):  # type: ignore[no-untyped-def]
            raise ConnectionError("chroma down")

    monkeypatch.setattr(retriever, "get_embeddings", lambda: object())
    monkeypatch.setattr(retriever, "get_chroma_client", lambda: BrokenChromaClient())
    monkeypatch.setattr(retriever, "search_bm25", lambda *args, **kwargs: [])

    with caplog.at_level(logging.INFO, logger=retriever.logger.name):
        results = retriever.retrieve_context(query="test query", collection_name=["coll_err"])

    assert results == []
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings, "Expected WARNING log on Chroma transport error"
    assert any(
        ("chroma down" in r.getMessage() or "failed to access chromadb collection" in r.getMessage().lower())
        and r.exc_info is not None
        for r in warnings
    )
    assert not any(
        r.levelno == logging.INFO and "does not exist in chromadb" in r.getMessage().lower() for r in caplog.records
    )


def test_query_does_not_hold_db_connection_during_retrieval_or_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """query_document must drop Depends(get_db) and release all DB sessions before retrieve_context/search_web/generate_answer."""
    sig = inspect.signature(main.query_document)
    assert "db" not in sig.parameters

    suffix = uuid.uuid4().hex[:8]
    tenant_id, raw_key = create_key_for_tenant(tenant_name=f"no_hold_db_org_{suffix}", is_admin=False)

    open_sessions: list[object] = []
    real_session_local = database.SessionLocal

    class _TrackedSession:
        def __init__(self) -> None:
            self._inner = real_session_local()
            self._closed = False
            open_sessions.append(self)

        def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
            return getattr(self._inner, name)

        def close(self) -> None:
            if not self._closed:
                self._closed = True
                if self in open_sessions:
                    open_sessions.remove(self)
            self._inner.close()

        def __enter__(self) -> _TrackedSession:
            return self

        def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore[no-untyped-def]
            self.close()

    def _tracked_factory() -> _TrackedSession:
        return _TrackedSession()

    monkeypatch.setattr(auth, "SessionLocal", _tracked_factory)
    monkeypatch.setattr(main, "SessionLocal", _tracked_factory)
    monkeypatch.setattr(database, "SessionLocal", _tracked_factory)

    observed_open_during: dict[str, int] = {}

    def _spy_retrieve(*args, **kwargs):  # type: ignore[no-untyped-def]
        observed_open_during["retrieve_context"] = len(open_sessions)
        return []

    def _spy_web(**kwargs):  # type: ignore[no-untyped-def]
        observed_open_during["search_web"] = len(open_sessions)
        return [
            {
                "content": "Web snippet",
                "title": "Web",
                "url": "https://example.com",
                "provider": "duckduckgo",
                "source_type": "web",
                "score": 0.9,
            }
        ]

    def _spy_generate(q, ctx):  # type: ignore[no-untyped-def]
        observed_open_during["generate_answer"] = len(open_sessions)
        return ("Answer without held DB session [1]", False)

    monkeypatch.setattr(main, "retrieve_context", _spy_retrieve)
    monkeypatch.setattr(main, "search_web", _spy_web)
    monkeypatch.setattr(main, "generate_answer", _spy_generate)

    client = TestClient(main.app)
    res = client.post(
        "/query",
        headers={"X-API-Key": raw_key},
        json={
            "question": "Does query hold DB connections?",
            "collection_name": f"coll_{suffix}",
            "enable_web_fallback": True,
            "enable_rerank": False,
        },
    )
    assert res.status_code == 200
    assert observed_open_during == {
        "retrieve_context": 0,
        "search_web": 0,
        "generate_answer": 0,
    }
    assert len(open_sessions) == 0

    with real_session_local() as verify_db:
        logs = verify_db.query(QueryLog).filter(QueryLog.tenant_id == tenant_id).all()
        assert len(logs) == 1


def test_query_document_wires_cache_version_to_get_and_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """query_document must read read_tenant_cache_version_strict once and pass cache_version=cache_ver to get/set_cached_response."""
    suffix = uuid.uuid4().hex[:8]
    tenant_id, raw_key = create_key_for_tenant(tenant_name=f"cache_ver_org_{suffix}", is_admin=False)

    observed_get_versions: list[object] = []
    observed_set_versions: list[object] = []

    monkeypatch.setattr(
        main,
        "read_tenant_cache_version_strict",
        lambda tid: 7 if tid == tenant_id else 0,
    )

    def _spy_get_cached(*args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        observed_get_versions.append(kwargs.get("cache_version"))

    def _spy_set_cached(*args, **kwargs):  # type: ignore[no-untyped-def]
        observed_set_versions.append(kwargs.get("cache_version"))
        return True

    monkeypatch.setattr(main, "get_cached_response", _spy_get_cached)
    monkeypatch.setattr(main, "set_cached_response", _spy_set_cached)
    monkeypatch.setattr(
        main,
        "retrieve_context",
        lambda *args, **kwargs: [
            {
                "content": "Local chunk content",
                "source": "doc.pdf",
                "page": 1,
                "score": 0.1,
                "rerank_score": 5.0,
                "collection_name": "c",
            }
        ],
    )
    monkeypatch.setattr(main, "generate_answer", lambda q, ctx: ("Cached versioned answer [1]", False))

    client = TestClient(main.app)
    res = client.post(
        "/query",
        headers={"X-API-Key": raw_key},
        json={
            "question": "Versioned cache test?",
            "collection_name": f"coll_{suffix}",
            "enable_web_fallback": False,
        },
    )
    assert res.status_code == 200
    assert observed_get_versions == [7]
    assert observed_set_versions == [7]


def test_query_endpoint_fails_closed_on_cache_version_redis_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /query must fail closed (miss cache, no stale :v0: hit, no writeback) when ver_key lookup raises Redis errors."""
    import fakeredis
    import redis

    fake_r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(cache, "CACHE_ENABLED", True)
    monkeypatch.setattr(cache, "get_redis_client", lambda: fake_r)

    suffix = uuid.uuid4().hex[:8]
    tenant_id, raw_key = create_key_for_tenant(tenant_name=f"fail_closed_q_{suffix}", is_admin=False)
    coll_name = f"coll_{suffix}"
    stale_question = "Fail closed stale v0 check?"
    fresh_question = "Fail closed fresh writeback check?"

    # Seed stale :v0: cache entry directly in Redis
    assert (
        cache.set_cached_response(
            tenant_id=tenant_id,
            question=stale_question,
            collection_names=[coll_name],
            response_data={
                "answer": "Stale v0 cached answer",
                "retrieval_mode": "local_document",
                "fallback_triggered": False,
                "sources": [],
            },
            enable_rerank=main.ENABLE_RERANKER,
            enable_web_fallback=False,
            web_provider=main.WEB_SEARCH_PROVIDER,
            cache_version=0,
        )
        is True
    )
    stale_v0_key = cache.build_cache_key(
        tenant_id=tenant_id,
        question=stale_question,
        collection_names=[coll_name],
        enable_rerank=main.ENABLE_RERANKER,
        enable_web_fallback=False,
        web_provider=main.WEB_SEARCH_PROVIDER,
        cache_version=0,
    )
    fresh_v0_key = cache.build_cache_key(
        tenant_id=tenant_id,
        question=fresh_question,
        collection_names=[coll_name],
        enable_rerank=main.ENABLE_RERANKER,
        enable_web_fallback=False,
        web_provider=main.WEB_SEARCH_PROVIDER,
        cache_version=0,
    )

    ver_key = cache.get_cache_version_key(tenant_id)
    real_get = fake_r.get
    assert real_get(stale_v0_key) is not None

    exc_to_raise: list[Exception] = [redis.ConnectionError("Transient Redis connection drop")]

    def _flaky_get(key: str):  # type: ignore[no-untyped-def]
        if key == ver_key:
            raise exc_to_raise[0]
        return real_get(key)

    monkeypatch.setattr(fake_r, "get", _flaky_get)

    get_calls: list[dict[str, object]] = []
    set_calls: list[dict[str, object]] = []
    orig_get_cached = main.get_cached_response
    orig_set_cached = main.set_cached_response

    def _spy_get_cached(*args, **kwargs):  # type: ignore[no-untyped-def]
        get_calls.append(kwargs)
        return orig_get_cached(*args, **kwargs)

    def _spy_set_cached(*args, **kwargs):  # type: ignore[no-untyped-def]
        set_calls.append(kwargs)
        return orig_set_cached(*args, **kwargs)

    monkeypatch.setattr(main, "get_cached_response", _spy_get_cached)
    monkeypatch.setattr(main, "set_cached_response", _spy_set_cached)
    monkeypatch.setattr(
        main,
        "retrieve_context",
        lambda *args, **kwargs: [
            {
                "content": "Fresh local chunk content",
                "source": "doc.pdf",
                "page": 1,
                "score": 0.1,
                "rerank_score": 5.0,
                "collection_name": "c",
            }
        ],
    )
    monkeypatch.setattr(main, "generate_answer", lambda q, ctx: ("Fresh non-cached answer [1]", False))

    client = TestClient(main.app)

    # 1. ConnectionError on ver_key: must miss cache (not serve stale :v0:) and not write back
    res_conn = client.post(
        "/query",
        headers={"X-API-Key": raw_key},
        json={
            "question": stale_question,
            "collection_name": coll_name,
            "enable_web_fallback": False,
        },
    )
    assert res_conn.status_code == 200
    body_conn = res_conn.json()
    assert body_conn["cached"] is False
    assert body_conn["answer"] == "Fresh non-cached answer [1]"
    assert get_calls == []
    assert set_calls == []

    # 2. TimeoutError on ver_key: must miss cache and not write back a new :v0: entry
    exc_to_raise[0] = redis.TimeoutError("Socket timeout reading ver_key")
    res_timeout = client.post(
        "/query",
        headers={"X-API-Key": raw_key},
        json={
            "question": fresh_question,
            "collection_name": coll_name,
            "enable_web_fallback": False,
        },
    )
    assert res_timeout.status_code == 200
    body_timeout = res_timeout.json()
    assert body_timeout["cached"] is False
    assert body_timeout["answer"] == "Fresh non-cached answer [1]"
    assert get_calls == []
    assert set_calls == []
    assert real_get(fresh_v0_key) is None


def test_singleton_embeddings_reused_across_uploads_and_retrievals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """embeddings.get_embeddings() is a thread-safe singleton reused across ingest and retriever."""
    import threading

    import embeddings
    import ingest
    import retriever

    assert retriever.get_embeddings is embeddings.get_embeddings

    init_calls: list[str] = []
    init_lock = threading.Lock()

    class FakeEmbeddings:
        def __init__(self, model_name: str) -> None:
            import time

            time.sleep(0.02)
            with init_lock:
                init_calls.append(model_name)

        def embed_query(self, text: str) -> list[float]:
            return [0.1, 0.2]

    monkeypatch.setattr(embeddings, "_EMBEDDINGS_INSTANCE", None)
    monkeypatch.setattr(embeddings, "HuggingFaceEmbeddings", FakeEmbeddings)

    # 1. Concurrent get_embeddings() calls instantiate only once
    barrier = threading.Barrier(8)
    instances: list[object] = []
    results_lock = threading.Lock()

    def _worker() -> None:
        barrier.wait(timeout=5.0)
        inst = embeddings.get_embeddings()
        with results_lock:
            instances.append(inst)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert len(instances) == 8
    assert len({id(x) for x in instances}) == 1
    assert init_calls == [config.EMBEDDING_MODEL]
    singleton = instances[0]

    # 2. ingest.embed_and_store reuses singleton across multiple uploads without re-instantiating
    captured_embedders: list[object] = []

    class FakeColl:
        metadata: ClassVar[dict[str, str]] = {"tenant_id": "t_singleton"}

    class FakeClient:
        def get_or_create_collection(self, name: str, metadata: dict | None = None) -> FakeColl:
            return FakeColl()

        def list_collections(self) -> list[object]:
            return []

    class FakeChroma:
        def __init__(self, client: object, collection_name: str, embedding_function: object) -> None:
            captured_embedders.append(embedding_function)

        def get(self, where: dict | None = None) -> dict:
            return {"ids": []}

        def add_texts(self, texts: list[str], metadatas: list[dict]) -> None:
            return None

    import bm25

    monkeypatch.setattr(ingest, "get_chroma_client", lambda: FakeClient())
    monkeypatch.setattr(ingest, "Chroma", FakeChroma)
    monkeypatch.setattr(bm25, "rebuild_bm25_from_chroma", lambda _c: True)

    ingest.embed_and_store(["chunk 1"], [{"source": "a.pdf"}], "coll_1", "a.pdf", tenant_id="t_singleton")
    ingest.embed_and_store(["chunk 2"], [{"source": "b.pdf"}], "coll_2", "b.pdf", tenant_id="t_singleton")

    # 3. retriever.retrieve_context also reuses the exact same singleton
    class FakeCollObj:
        name = "coll_1"

    class FakeRetrieverClient:
        def get_collection(self, name: str) -> FakeCollObj:
            if name == "coll_1":
                return FakeCollObj()
            raise ValueError(f"Collection {name} does not exist")

    class FakeRetrieverChroma:
        def __init__(self, client: object, collection_name: str, embedding_function: object) -> None:
            captured_embedders.append(embedding_function)

        def similarity_search_with_score(self, query: str, **kwargs: object) -> list[tuple[object, float]]:
            return []

    monkeypatch.setattr(retriever, "get_chroma_client", lambda: FakeRetrieverClient())
    monkeypatch.setattr(retriever, "Chroma", FakeRetrieverChroma)
    monkeypatch.setattr(retriever, "search_bm25", lambda **kwargs: [])

    retriever.retrieve_context("hello", "coll_1", enable_rerank=False)

    assert len(captured_embedders) == 3
    assert all(emb is singleton for emb in captured_embedders)
    assert len(init_calls) == 1
