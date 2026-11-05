"""Shared embeddings singleton, PDF upload validation, and atomic ingestion task tests."""

from __future__ import annotations

import asyncio
import os
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Ensure backend and tests helpers are importable
sys.path.insert(0, os.path.abspath("backend"))
sys.path.insert(0, os.path.abspath("tests"))

import database
import main
from helpers import create_key_for_tenant
from models import DocumentRecord, IngestionTask, Tenant


def _make_valid_pdf_bytes(text: str = "Security Hardening Test PDF Content.") -> bytes:
    """Create minimal valid in-memory PDF bytes using PyMuPDF."""
    import fitz

    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 100), text, fontsize=12)
        return doc.tobytes()


def test_upload_rejects_invalid_magic_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /upload must reject non-PDF payloads (missing or truncated %PDF- header) with 400 and clean temp files."""
    upload_dir = tmp_path / "uploads_magic"
    upload_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(main, "UPLOAD_DIR", str(upload_dir))

    suffix = uuid.uuid4().hex[:8]
    _, raw_key = create_key_for_tenant(tenant_name=f"magic_org_{suffix}", is_admin=False)
    client = TestClient(main.app)
    headers = {"X-API-Key": raw_key}

    # 1. Plain text disguised with .pdf extension
    res_bad = client.post(
        "/upload",
        headers=headers,
        files={"file": ("spoofed.pdf", b"<html>not a pdf</html>", "application/pdf")},
        data={"collection_name": f"magic_coll_{suffix}"},
    )
    assert res_bad.status_code == 400
    assert "%PDF-" in res_bad.json()["detail"] or "Invalid PDF" in res_bad.json()["detail"]

    # 2. Truncated header (< 5 bytes)
    res_short = client.post(
        "/upload",
        headers=headers,
        files={"file": ("short.pdf", b"%PDF", "application/pdf")},
        data={"collection_name": f"magic_coll_{suffix}"},
    )
    assert res_short.status_code == 400
    assert list(upload_dir.iterdir()) == []


def test_upload_rejects_non_ascii_pdf_filename() -> None:
    """POST /upload must run secure_filename before checking .pdf suffix so non-ASCII '文档.pdf' -> 'pdf' is rejected."""
    suffix = uuid.uuid4().hex[:8]
    _, raw_key = create_key_for_tenant(tenant_name=f"nonascii_org_{suffix}", is_admin=False)
    client = TestClient(main.app)
    pdf_bytes = _make_valid_pdf_bytes("Non-ASCII filename test.")

    res = client.post(
        "/upload",
        headers={"X-API-Key": raw_key},
        files={"file": ("文档.pdf", pdf_bytes, "application/pdf")},
        data={"collection_name": f"nonascii_coll_{suffix}"},
    )
    assert res.status_code == 400
    assert "Only PDF files are supported" in res.json()["detail"]


def test_upload_duplicate_document_record_prevented_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-uploading an existing document with force=False must not insert duplicate DocumentRecord rows (sync & async)."""
    import time

    suffix = uuid.uuid4().hex[:8]
    tenant_id, raw_key = create_key_for_tenant(tenant_name=f"dup_doc_org_{suffix}", is_admin=False)
    client = TestClient(main.app)
    headers = {"X-API-Key": raw_key}
    monkeypatch.setattr(main, "ENV", "development")

    invalidated_tenants: list[str] = []
    orig_main_invalidate = main.invalidate_tenant_cache

    def _spy_main_invalidate(tid: str) -> int:
        invalidated_tenants.append(tid)
        return orig_main_invalidate(tid)

    monkeypatch.setattr(main, "invalidate_tenant_cache", _spy_main_invalidate)

    import tasks

    orig_tasks_invalidate = tasks.invalidate_tenant_cache

    def _spy_tasks_invalidate(tid: str) -> int:
        invalidated_tenants.append(tid)
        return orig_tasks_invalidate(tid)

    monkeypatch.setattr(tasks, "invalidate_tenant_cache", _spy_tasks_invalidate)

    # 1. Sync mode duplicate check
    sync_coll = f"dup_sync_{suffix}"
    sync_pdf = _make_valid_pdf_bytes("Sync duplicate prevention unique content alpha.")
    res_sync_1 = client.post(
        "/upload?sync=true",
        headers=headers,
        files={"file": ("dup_sync.pdf", sync_pdf, "application/pdf")},
        data={"collection_name": sync_coll, "force": "false"},
    )
    assert res_sync_1.status_code == 200
    assert res_sync_1.json()["total_chunks"] >= 1
    assert len(invalidated_tenants) == 1

    res_sync_2 = client.post(
        "/upload?sync=true",
        headers=headers,
        files={"file": ("dup_sync.pdf", sync_pdf, "application/pdf")},
        data={"collection_name": sync_coll, "force": "false"},
    )
    assert res_sync_2.status_code == 200
    assert res_sync_2.json()["total_chunks"] == 0
    assert "already ingested" in res_sync_2.json()["message"]
    assert len(invalidated_tenants) == 1

    with database.SessionLocal() as db:
        sync_records = (
            db.query(DocumentRecord)
            .filter(
                DocumentRecord.tenant_id == tenant_id,
                DocumentRecord.collection_name == sync_coll,
                DocumentRecord.filename == "dup_sync.pdf",
            )
            .all()
        )
        assert len(sync_records) == 1
        assert sync_records[0].chunk_count >= 1

    # 2. Async mode duplicate check
    async_coll = f"dup_async_{suffix}"
    async_pdf = _make_valid_pdf_bytes("Async duplicate prevention unique content beta.")
    res_async_1 = client.post(
        "/upload",
        headers=headers,
        files={"file": ("dup_async.pdf", async_pdf, "application/pdf")},
        data={"collection_name": async_coll, "force": "false"},
    )
    assert res_async_1.status_code == 202
    assert res_async_1.json()["status"] == "pending"
    task_1 = res_async_1.json()["task_id"]

    for _ in range(40):
        t1 = client.get(f"/tasks/{task_1}", headers=headers).json()
        if t1["status"] == "completed":
            break
        time.sleep(0.1)
    assert t1["status"] == "completed"
    assert t1["total_chunks"] >= 1
    assert len(invalidated_tenants) == 2

    res_async_2 = client.post(
        "/upload",
        headers=headers,
        files={"file": ("dup_async.pdf", async_pdf, "application/pdf")},
        data={"collection_name": async_coll, "force": "false"},
    )
    assert res_async_2.status_code == 202
    assert res_async_2.json()["status"] == "pending"
    task_2 = res_async_2.json()["task_id"]

    for _ in range(40):
        t2 = client.get(f"/tasks/{task_2}", headers=headers).json()
        if t2["status"] == "completed":
            break
        time.sleep(0.1)
    assert t2["status"] == "completed"
    assert t2["total_chunks"] == 0
    assert len(invalidated_tenants) == 2

    with database.SessionLocal() as db:
        async_records = (
            db.query(DocumentRecord)
            .filter(
                DocumentRecord.tenant_id == tenant_id,
                DocumentRecord.collection_name == async_coll,
                DocumentRecord.filename == "dup_async.pdf",
            )
            .all()
        )
        assert len(async_records) == 1
        assert async_records[0].chunk_count >= 1


def test_lifespan_sweeps_orphaned_tasks_on_startup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup lifespan sweeps pending/processing IngestionTasks into stale without touching completed/failed."""
    db_file = tmp_path / "sweep_startup.db"
    sweep_engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )
    SweepSession = sessionmaker(autocommit=False, autoflush=False, bind=sweep_engine)
    try:
        database.Base.metadata.create_all(bind=sweep_engine)
        with SweepSession() as db:
            t = Tenant(id="sweep_tenant", name="sweep_org", is_active=True)
            db.add(t)
            db.flush()
            db.add_all(
                [
                    IngestionTask(
                        id="task_pending",
                        tenant_id=t.id,
                        collection_name="c",
                        filename="p.pdf",
                        status="pending",
                    ),
                    IngestionTask(
                        id="task_proc",
                        tenant_id=t.id,
                        collection_name="c",
                        filename="r.pdf",
                        status="processing",
                    ),
                    IngestionTask(
                        id="task_done",
                        tenant_id=t.id,
                        collection_name="c",
                        filename="d.pdf",
                        status="completed",
                        total_chunks=4,
                    ),
                    IngestionTask(
                        id="task_err",
                        tenant_id=t.id,
                        collection_name="c",
                        filename="e.pdf",
                        status="failed",
                        error_message="Bad PDF",
                    ),
                ]
            )
            db.commit()

        monkeypatch.setattr(database, "engine", sweep_engine)
        monkeypatch.setattr(main, "SessionLocal", SweepSession)

        async def _run_lifespan() -> None:
            async with main.lifespan(main.app):
                pass

        asyncio.run(_run_lifespan())

        with SweepSession() as db:
            p = db.query(IngestionTask).filter(IngestionTask.id == "task_pending").one()
            r = db.query(IngestionTask).filter(IngestionTask.id == "task_proc").one()
            d = db.query(IngestionTask).filter(IngestionTask.id == "task_done").one()
            e = db.query(IngestionTask).filter(IngestionTask.id == "task_err").one()

            assert p.status == "stale"
            assert p.error_message == "Task interrupted by server restart."
            assert p.completed_at is not None

            assert r.status == "stale"
            assert r.error_message == "Task interrupted by server restart."
            assert r.completed_at is not None

            assert d.status == "completed"
            assert d.total_chunks == 4
            assert d.error_message is None

            assert e.status == "failed"
            assert e.error_message == "Bad PDF"
    finally:
        sweep_engine.dispose()


def test_mark_stale_tasks_does_not_overwrite_completed() -> None:
    """Atomic mark_stale_tasks SQL UPDATE must never overwrite a completed task back to stale."""
    from datetime import datetime, timedelta, timezone

    import tasks

    suffix = uuid.uuid4().hex[:8]
    tenant_id, _ = create_key_for_tenant(tenant_name=f"atomic_stale_{suffix}", is_admin=False)
    old_time = datetime.now(timezone.utc) - timedelta(minutes=20)
    completed_id = f"done_{suffix}"
    stale_pending_id = f"pend_{suffix}"

    with database.SessionLocal() as db:
        db.add_all(
            [
                IngestionTask(
                    id=completed_id,
                    tenant_id=tenant_id,
                    collection_name="c",
                    filename="done.pdf",
                    status="completed",
                    total_chunks=7,
                    created_at=old_time,
                    updated_at=old_time,
                    completed_at=old_time,
                ),
                IngestionTask(
                    id=stale_pending_id,
                    tenant_id=tenant_id,
                    collection_name="c",
                    filename="pend.pdf",
                    status="pending",
                    created_at=old_time,
                    updated_at=old_time,
                ),
            ]
        )
        db.commit()

        assert tasks.mark_stale_tasks(db, tenant_id=tenant_id, task_id=completed_id) == 0
        updated = tasks.mark_stale_tasks(db, tenant_id=tenant_id)
        assert updated == 1

        done_row = db.query(IngestionTask).filter(IngestionTask.id == completed_id).one()
        pend_row = db.query(IngestionTask).filter(IngestionTask.id == stale_pending_id).one()
        assert done_row.status == "completed"
        assert done_row.total_chunks == 7
        assert done_row.error_message is None
        assert pend_row.status == "stale"


def test_extract_document_structure_closes_fitz_handle_on_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """extract_document_structure uses `with fitz.open(...)` so Windows file handles close on error."""
    import ingest

    pdf_path = tmp_path / "handle_cleanup.pdf"
    pdf_path.write_bytes(_make_valid_pdf_bytes("Handle cleanup test."))

    def _boom(_doc: object) -> float:
        raise RuntimeError("Simulated parser crash while document is open")

    monkeypatch.setattr(ingest, "_detect_body_font_size", _boom)

    opened_docs: list[object] = []
    real_fitz_open = ingest.fitz.open

    def _spy_open(*args, **kwargs):  # type: ignore[no-untyped-def]
        d = real_fitz_open(*args, **kwargs)
        opened_docs.append(d)
        return d

    monkeypatch.setattr(ingest.fitz, "open", _spy_open)

    with pytest.raises(RuntimeError, match="Simulated parser crash"):
        ingest.extract_document_structure(str(pdf_path))

    assert len(opened_docs) == 1
    assert getattr(opened_docs[0], "is_closed", False) is True

    # On Windows, an unclosed fitz.Document handle raises PermissionError on os.remove
    os.remove(pdf_path)
    assert not pdf_path.exists()


def test_force_reingest_updates_existing_document_record_without_duplicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-ingesting same file with force=True must update existing DocumentRecord instead of duplicating."""
    from ingest import IngestResult

    suffix = uuid.uuid4().hex[:8]
    tenant_id, raw_key = create_key_for_tenant(tenant_name=f"reingest_org_{suffix}", is_admin=False)
    coll_name = f"reingest_coll_{suffix}"

    monkeypatch.setattr(main, "ENV", "development")
    monkeypatch.setattr(main, "invalidate_tenant_cache", lambda tid: 1)

    results = iter(
        [
            IngestResult(message="Ingested v1", chunks_added=5, skipped=False),
            IngestResult(message="Ingested v2", chunks_added=9, skipped=False),
        ]
    )
    monkeypatch.setattr(main, "ingest_pdf", lambda *args, **kwargs: next(results))

    client = TestClient(main.app)
    r1 = client.post(
        "/upload?sync=true&force=true",
        headers={"X-API-Key": raw_key},
        files={"file": ("policy.pdf", b"%PDF-1.4 v1 content", "application/pdf")},
        data={"collection_name": coll_name, "doc_title": "Policy V1", "category": "hr"},
    )
    assert r1.status_code == 200

    r2 = client.post(
        "/upload?sync=true&force=true",
        headers={"X-API-Key": raw_key},
        files={"file": ("policy.pdf", b"%PDF-1.4 v2 content", "application/pdf")},
        data={"collection_name": coll_name, "doc_title": "Policy V2", "category": "legal"},
    )
    assert r2.status_code == 200

    with database.SessionLocal() as db:
        rows = (
            db.query(DocumentRecord)
            .filter(
                DocumentRecord.tenant_id == tenant_id,
                DocumentRecord.collection_name == coll_name,
                DocumentRecord.filename == "policy.pdf",
            )
            .all()
        )
        assert len(rows) == 1
        assert rows[0].chunk_count == 9
        assert rows[0].doc_title == "Policy V2"
        assert rows[0].category == "legal"
