"""BM25 lock isolation, sidecar inspection, and collection ownership tests."""

from __future__ import annotations

import contextlib
import inspect
import os
import sys
import uuid
from pathlib import Path
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

# Ensure backend and tests helpers are importable
sys.path.insert(0, os.path.abspath("backend"))
sys.path.insert(0, os.path.abspath("tests"))

import auth
import config
import database
import main
from helpers import create_key_for_tenant
from models import ApiKey, DocumentRecord, Tenant


def test_bm25_path_configured_and_dead_constant_removed() -> None:
    """Verify BM25_PATH exists with default and unused WEB_SEARCH_FALLBACK_DISTANCE_THRESHOLD is gone."""
    assert hasattr(config, "BM25_PATH")
    assert isinstance(config.BM25_PATH, str)
    assert config.BM25_PATH == os.getenv("BM25_PATH", "data/bm25_indices")
    assert not hasattr(config, "WEB_SEARCH_FALLBACK_DISTANCE_THRESHOLD")


def test_bm25_delete_not_resurrected_and_uses_bm25_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BM25 files reside under BM25_PATH, dead alias is removed, and rebuild/delete race never resurrects files."""
    import threading
    import time

    import bm25

    assert not hasattr(bm25, "get_bm25_index")

    bm25_dir = tmp_path / "bm25_indices"
    chroma_dir = tmp_path / "chroma_db"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(bm25, "BM25_PATH", str(bm25_dir))

    coll_name = f"race_coll_{uuid.uuid4().hex[:8]}"
    json_path, pkl_path = bm25.get_bm25_paths(coll_name)
    assert Path(json_path).parent == bm25_dir
    assert Path(pkl_path).parent == bm25_dir

    with bm25._CACHE_LOCK:
        bm25._INDEX_CACHE.pop(coll_name, None)

    bm25.build_and_save_bm25_index(
        coll_name,
        ["initial corpus text"],
        [{"source": "init.pdf", "tenant_id": "t_race"}],
        tenant_id="t_race",
    )
    assert os.path.exists(json_path)
    assert not (chroma_dir / f"{coll_name}_bm25.json").exists()

    in_get = threading.Event()
    delete_started = threading.Event()
    allow_finish = threading.Event()

    class SlowFakeCollection:
        metadata: ClassVar[dict[str, str]] = {"tenant_id": "t_race"}

        def get(self, include: list[str] | None = None) -> dict:
            in_get.set()
            allow_finish.wait(timeout=5.0)
            return {
                "documents": ["resurrected corpus text"],
                "metadatas": [{"source": "init.pdf", "tenant_id": "t_race"}],
            }

    class SlowFakeChromaClient:
        def get_collection(self, name: str) -> SlowFakeCollection:
            return SlowFakeCollection()

    monkeypatch.setattr(bm25, "get_chroma_client", lambda: SlowFakeChromaClient())

    rebuild_errors: list[BaseException] = []
    delete_errors: list[BaseException] = []

    def _run_rebuild() -> None:
        try:
            bm25.rebuild_bm25_from_chroma(coll_name)
        except BaseException as exc:  # noqa: BLE001  # pragma: no cover - diagnostic capture
            rebuild_errors.append(exc)

    def _run_delete() -> None:
        try:
            delete_started.set()
            bm25.delete_bm25_index(coll_name)
        except BaseException as exc:  # noqa: BLE001  # pragma: no cover - diagnostic capture
            delete_errors.append(exc)

    t_rebuild = threading.Thread(target=_run_rebuild)
    t_rebuild.start()
    assert in_get.wait(timeout=5.0)

    t_delete = threading.Thread(target=_run_delete)
    t_delete.start()
    assert delete_started.wait(timeout=5.0)
    time.sleep(0.05)

    allow_finish.set()
    t_rebuild.join(timeout=5.0)
    t_delete.join(timeout=5.0)

    assert not rebuild_errors
    assert not delete_errors
    assert not os.path.exists(json_path)
    with bm25._CACHE_LOCK:
        assert coll_name not in bm25._INDEX_CACHE

    # Verify load_bm25_index cold-miss rebuild does not self-deadlock on RLock
    reloaded = bm25.load_bm25_index(coll_name)
    assert reloaded is not None
    assert reloaded["chunks"] == ["resurrected corpus text"]
    assert os.path.exists(json_path)


def test_delete_collection_skips_foreign_bm25_sidecar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DELETE /collections/{name} deletes only caller's owned BM25 sidecars and skips foreign ones."""
    import json

    import bm25
    from auth import TenantContext

    database.init_db()

    bm25_dir = tmp_path / "bm25_sidecars"
    monkeypatch.setattr(bm25, "BM25_PATH", str(bm25_dir))

    suffix = uuid.uuid4().hex[:6]
    tenant_a_id, _ = create_key_for_tenant(tenant_name=f"bm25_foreign_owner_{suffix}", is_admin=False)

    long_tid_b = f"tenant_{uuid.uuid4().hex[:29]}"  # 36 chars -> distinct pre_migration candidate
    raw_key_b, key_hash_b, key_prefix_b = auth.generate_api_key()
    with database.SessionLocal() as db:
        t_b = Tenant(id=long_tid_b, name=f"bm25_caller_b_{suffix}", is_active=True)
        db.add(t_b)
        db.flush()
        db.add(
            ApiKey(
                tenant_id=t_b.id,
                key_hash=key_hash_b,
                key_prefix=key_prefix_b,
                name="Caller B Key",
                rate_limit_rpm=60,
                is_active=True,
                is_admin=False,
            )
        )
        db.commit()

    coll_name = f"guard_coll_{suffix}"
    ctx_b = TenantContext(
        tenant_id=long_tid_b,
        tenant_name=f"bm25_caller_b_{suffix}",
        api_key_id="kb",
        key_prefix=key_prefix_b,
        rate_limit_rpm=60,
    )
    scoped_b = ctx_b.get_scoped_collection_name(coll_name)
    pre_mig_b = ctx_b.get_pre_migration_scoped_collection_name(coll_name)
    assert pre_mig_b is not None and pre_mig_b != scoped_b

    chroma_client = main.get_chroma_client()
    coll = chroma_client.create_collection(scoped_b, metadata={"tenant_id": long_tid_b})
    coll.add(
        ids=["chunk_b1"],
        documents=["Caller B owned document content."],
        metadatas=[{"tenant_id": long_tid_b, "source": "b.pdf", "page": 1}],
    )
    bm25.build_and_save_bm25_index(
        scoped_b,
        ["Caller B owned document content."],
        [{"tenant_id": long_tid_b, "source": "b.pdf", "page": 1}],
        tenant_id=long_tid_b,
    )

    scoped_json, _ = bm25.get_bm25_paths(scoped_b)
    foreign_json, _ = bm25.get_bm25_paths(pre_mig_b)
    os.makedirs(bm25_dir, exist_ok=True)
    with open(foreign_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "tenant_id": tenant_a_id,
                "corpus_chunk_ids": ["a1"],
                "avgdl": 3.0,
                "corpus_size": 1,
                "chunks": ["Tenant A secret sidecar"],
                "metadatas": [{"tenant_id": tenant_a_id}],
            },
            f,
        )

    try:
        assert os.path.exists(scoped_json)
        assert os.path.exists(foreign_json)

        client = TestClient(main.app)
        res = client.delete(f"/collections/{coll_name}", headers={"X-API-Key": raw_key_b})
        assert res.status_code == 200

        assert not os.path.exists(scoped_json)
        assert os.path.exists(foreign_json)
    finally:
        with contextlib.suppress(Exception):
            chroma_client.delete_collection(scoped_b)
        bm25.delete_bm25_index(scoped_b)
        if os.path.exists(foreign_json):
            os.remove(foreign_json)


def test_collection_management_routes_do_not_hold_db_across_chroma_io(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """list_collections, delete_collection, and reset_tenant_collections must release DB sessions before Chroma/BM25 I/O."""
    for fn in (main.list_collections, main.delete_collection, main.reset_tenant_collections):
        sig = inspect.signature(fn)
        assert "db" not in sig.parameters, f"{fn.__name__} must not depend on get_db"

    suffix = uuid.uuid4().hex[:8]
    tenant_id, raw_key = create_key_for_tenant(tenant_name=f"io_route_org_{suffix}", is_admin=False)
    coll_a = f"coll_a_{suffix}"
    coll_b = f"coll_b_{suffix}"

    from auth import TenantContext

    ctx = TenantContext(
        tenant_id=tenant_id,
        tenant_name=f"io_route_org_{suffix}",
        api_key_id="k1",
        key_prefix="sk_test_",
        rate_limit_rpm=100,
    )
    phys_a = ctx.get_scoped_collection_name(coll_a)
    phys_b = ctx.get_scoped_collection_name(coll_b)

    with database.SessionLocal() as db:
        db.add(
            DocumentRecord(
                tenant_id=tenant_id,
                collection_name=coll_a,
                filename="a.pdf",
                doc_title="A",
                category="cat",
                chunk_count=2,
                file_path="a.pdf",
                upload_date="2026-01-01",
            )
        )
        db.add(
            DocumentRecord(
                tenant_id=tenant_id,
                collection_name=coll_b,
                filename="b.pdf",
                doc_title="B",
                category="cat",
                chunk_count=3,
                file_path="b.pdf",
                upload_date="2026-01-01",
            )
        )
        db.commit()

    real_session_local = database.SessionLocal
    open_sessions: list[object] = []

    class SpySession:
        def __init__(self) -> None:
            self._inner = real_session_local()
            self.is_open = True
            open_sessions.append(self)

        def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
            return getattr(self._inner, name)

        def close(self) -> None:
            if self.is_open:
                self.is_open = False
            self._inner.close()

        def __enter__(self) -> SpySession:
            return self

        def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore[no-untyped-def]
            self.close()

    def _assert_no_open_db(op_name: str) -> None:
        assert all(not getattr(s, "is_open", False) for s in open_sessions), (
            f"DB session was held open during {op_name}"
        )

    class FakeColl:
        def __init__(self, name: str, tid: str) -> None:
            self.name = name
            self.metadata = {"tenant_id": tid}

    existing = {
        phys_a: FakeColl(phys_a, tenant_id),
        phys_b: FakeColl(phys_b, tenant_id),
    }

    class SpyChromaClient:
        def list_collections(self):  # type: ignore[no-untyped-def]
            _assert_no_open_db("chroma_client.list_collections")
            return list(existing.values())

        def delete_collection(self, name: str) -> None:
            _assert_no_open_db(f"chroma_client.delete_collection({name})")
            existing.pop(name, None)

    def spy_delete_bm25(name: str) -> bool:
        _assert_no_open_db(f"delete_bm25_index({name})")
        return True

    monkeypatch.setattr(main, "SessionLocal", SpySession)
    monkeypatch.setattr(main, "get_chroma_client", lambda: SpyChromaClient())
    monkeypatch.setattr(main, "delete_bm25_index", spy_delete_bm25)
    monkeypatch.setattr(main, "invalidate_tenant_cache", lambda tid: 1)

    client = TestClient(main.app)

    res_list = client.get("/collections", headers={"X-API-Key": raw_key})
    assert res_list.status_code == 200
    assert sorted(res_list.json()["collections"]) == sorted([coll_a, coll_b])

    res_del = client.delete(f"/collections/{coll_a}", headers={"X-API-Key": raw_key})
    assert res_del.status_code == 200

    res_reset = client.post("/reset", headers={"X-API-Key": raw_key})
    assert res_reset.status_code == 200


def test_inspect_bm25_sidecar_atomic_under_lock(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """inspect_bm25_sidecar must return (json_exists, pkl_exists, tenant_id) atomically under collection lock without pickle."""
    import json
    import pickle

    import bm25

    monkeypatch.setattr(bm25, "BM25_PATH", str(tmp_path))
    monkeypatch.setattr(
        pickle,
        "load",
        lambda *a, **kw: pytest.fail("pickle.load must never be called by inspect_bm25_sidecar"),
    )
    monkeypatch.setattr(
        pickle,
        "loads",
        lambda *a, **kw: pytest.fail("pickle.loads must never be called by inspect_bm25_sidecar"),
    )

    lock_events: list[tuple[str, str]] = []
    orig_get_lock = bm25._get_collection_lock

    class SpyRLock:
        def __init__(self, name: str, inner: object) -> None:
            self._name = name
            self._inner = inner

        def __enter__(self) -> SpyRLock:
            lock_events.append(("enter", self._name))
            self._inner.__enter__()  # type: ignore[attr-defined]
            return self

        def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore[no-untyped-def]
            self._inner.__exit__(exc_type, exc_val, exc_tb)  # type: ignore[attr-defined]
            lock_events.append(("exit", self._name))

    monkeypatch.setattr(
        bm25,
        "_get_collection_lock",
        lambda name: SpyRLock(name, orig_get_lock(name)),
    )

    # 1. Absent sidecars
    assert bm25.inspect_bm25_sidecar("absent_coll") == (False, False, None)
    assert lock_events[-2:] == [("enter", "absent_coll"), ("exit", "absent_coll")]

    # 2. Both .json (root tenant_id) and .pkl present
    json_p, pkl_p = bm25.get_bm25_paths("both_coll")
    Path(json_p).write_text(json.dumps({"tenant_id": "tenant_root", "chunks": []}), encoding="utf-8")
    Path(pkl_p).write_bytes(b"corrupt_pickle_payload_must_never_be_loaded")
    assert bm25.inspect_bm25_sidecar("both_coll") == (True, True, "tenant_root")
    assert lock_events[-2:] == [("enter", "both_coll"), ("exit", "both_coll")]

    # 3. Only .pkl present
    _, pkl_only_p = bm25.get_bm25_paths("pkl_only_coll")
    Path(pkl_only_p).write_bytes(b"legacy_pickle_bytes")
    assert bm25.inspect_bm25_sidecar("pkl_only_coll") == (False, True, None)

    # 4. JSON with metadata-level tenant_id only
    json_meta_p, _ = bm25.get_bm25_paths("meta_coll")
    Path(json_meta_p).write_text(
        json.dumps({"chunks": ["hi"], "metadatas": [{"tenant_id": "tenant_meta"}]}),
        encoding="utf-8",
    )
    assert bm25.inspect_bm25_sidecar("meta_coll") == (True, False, "tenant_meta")
