"""Retriever isolation, Chroma error observability, and embeddings singleton tests."""

from __future__ import annotations

import os
import sys
from typing import ClassVar

import pytest

# Ensure backend is importable
sys.path.insert(0, os.path.abspath("backend"))

import config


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
            raise AssertionError(
                "list_collections must not be called in retrieve_context"
            )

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
        results = retriever.retrieve_context(
            query="test query", collection_name=["coll_err"]
        )

    assert results == []
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings, "Expected WARNING log on Chroma transport error"
    assert any(
        (
            "chroma down" in r.getMessage()
            or "failed to access chromadb collection" in r.getMessage().lower()
        )
        and r.exc_info is not None
        for r in warnings
    )
    assert not any(
        r.levelno == logging.INFO
        and "does not exist in chromadb" in r.getMessage().lower()
        for r in caplog.records
    )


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
        def get_or_create_collection(
            self, name: str, metadata: dict | None = None
        ) -> FakeColl:
            return FakeColl()

        def list_collections(self) -> list[object]:
            return []

    class FakeChroma:
        def __init__(
            self, client: object, collection_name: str, embedding_function: object
        ) -> None:
            captured_embedders.append(embedding_function)

        def get(self, where: dict | None = None) -> dict:
            return {"ids": []}

        def add_texts(self, texts: list[str], metadatas: list[dict]) -> None:
            return None

    import bm25

    monkeypatch.setattr(ingest, "get_chroma_client", lambda: FakeClient())
    monkeypatch.setattr(ingest, "Chroma", FakeChroma)
    monkeypatch.setattr(bm25, "rebuild_bm25_from_chroma", lambda _c: True)

    ingest.embed_and_store(
        ["chunk 1"], [{"source": "a.pdf"}], "coll_1", "a.pdf", tenant_id="t_singleton"
    )
    ingest.embed_and_store(
        ["chunk 2"], [{"source": "b.pdf"}], "coll_2", "b.pdf", tenant_id="t_singleton"
    )

    # 3. retriever.retrieve_context also reuses the exact same singleton
    class FakeCollObj:
        name = "coll_1"

    class FakeRetrieverClient:
        def get_collection(self, name: str) -> FakeCollObj:
            if name == "coll_1":
                return FakeCollObj()
            raise ValueError(f"Collection {name} does not exist")

    class FakeRetrieverChroma:
        def __init__(
            self, client: object, collection_name: str, embedding_function: object
        ) -> None:
            captured_embedders.append(embedding_function)

        def similarity_search_with_score(
            self, query: str, **kwargs: object
        ) -> list[tuple[object, float]]:
            return []

    monkeypatch.setattr(retriever, "get_chroma_client", lambda: FakeRetrieverClient())
    monkeypatch.setattr(retriever, "Chroma", FakeRetrieverChroma)
    monkeypatch.setattr(retriever, "search_bm25", lambda **kwargs: [])

    retriever.retrieve_context("hello", "coll_1", enable_rerank=False)

    assert len(captured_embedders) == 3
    assert all(emb is singleton for emb in captured_embedders)
    assert len(init_calls) == 1
