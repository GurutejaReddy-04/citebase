"""
Asynchronous ingestion worker.

Executes parsing, embedding, and BM25 index generation in-process via FastAPI BackgroundTasks,
avoiding the operational tax of an external task broker at this scale.
"""

import logging
import os
import threading
import time
from datetime import timedelta

from cache import invalidate_tenant_cache
from database import SessionLocal
from ingest import IngestResult, ingest_pdf
from models import DocumentRecord, IngestionTask, get_utc_now
from sqlalchemy import func
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

HEARTBEAT_INTERVAL_SECONDS = 15.0
PENDING_STALE_SECONDS = 300
PROCESSING_STALE_SECONDS = 600


def record_ingested_document(
    db: Session,
    *,
    tenant_id: str,
    collection_name: str,
    filename: str,
    doc_title: str | None,
    category: str | None,
    file_path: str,
    result: IngestResult,
) -> bool:
    """Upsert a DocumentRecord on the DB session only when chunks were actually stored.

    Returns True when a record was inserted or updated, False if ingestion was skipped or empty.
    """
    if result.skipped or result.chunks_added <= 0:
        return False

    resolved_title = doc_title or filename
    resolved_category = category or "uncategorized"
    upload_date = time.strftime("%Y-%m-%d")

    existing = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.tenant_id == tenant_id,
            DocumentRecord.collection_name == collection_name,
            DocumentRecord.filename == filename,
        )
        .first()
    )
    if existing is not None:
        existing.doc_title = resolved_title
        existing.category = resolved_category
        existing.chunk_count = result.chunks_added
        existing.file_path = file_path
        existing.upload_date = upload_date
        return True

    doc_record = DocumentRecord(
        tenant_id=tenant_id,
        collection_name=collection_name,
        filename=filename,
        doc_title=resolved_title,
        category=resolved_category,
        chunk_count=result.chunks_added,
        file_path=file_path,
        upload_date=upload_date,
    )
    db.add(doc_record)
    return True


def sweep_orphaned_tasks_on_startup(db: Session) -> int:
    """Atomically mark leftover pending or processing tasks as stale after a restart."""
    now = get_utc_now()
    updated = (
        db.query(IngestionTask)
        .filter(IngestionTask.status.in_(("pending", "processing")))
        .update(
            {
                IngestionTask.status: "stale",
                IngestionTask.error_message: "Task interrupted by server restart.",
                IngestionTask.completed_at: now,
                IngestionTask.updated_at: now,
            },
            synchronize_session=False,
        )
    )
    db.commit()
    if updated:
        logger.warning("Startup sweep marked %d orphaned ingestion task(s) as stale.", updated)
    return int(updated)


def mark_stale_tasks(
    db: Session,
    tenant_id: str,
    task_id: str | None = None,
) -> int:
    """Atomically transition timed-out pending/processing tasks for a tenant to stale.

    Uses conditional SQL UPDATE predicates so a concurrent worker completion
    can never be overwritten back to 'stale'.
    """
    now = get_utc_now()
    pending_cutoff = now - timedelta(seconds=PENDING_STALE_SECONDS)
    proc_cutoff = now - timedelta(seconds=PROCESSING_STALE_SECONDS)

    pending_filters = [
        IngestionTask.tenant_id == tenant_id,
        IngestionTask.status == "pending",
        IngestionTask.created_at < pending_cutoff,
    ]
    proc_filters = [
        IngestionTask.tenant_id == tenant_id,
        IngestionTask.status == "processing",
        func.coalesce(IngestionTask.updated_at, IngestionTask.created_at) < proc_cutoff,
    ]
    if task_id is not None:
        pending_filters.append(IngestionTask.id == task_id)
        proc_filters.append(IngestionTask.id == task_id)

    pending_updated = (
        db.query(IngestionTask)
        .filter(*pending_filters)
        .update(
            {
                IngestionTask.status: "stale",
                IngestionTask.error_message: "Task timed out waiting for worker pickup.",
                IngestionTask.completed_at: now,
                IngestionTask.updated_at: now,
            },
            synchronize_session=False,
        )
    )
    proc_updated = (
        db.query(IngestionTask)
        .filter(*proc_filters)
        .update(
            {
                IngestionTask.status: "stale",
                IngestionTask.error_message: "Task timed out or was interrupted by a server restart.",
                IngestionTask.completed_at: now,
                IngestionTask.updated_at: now,
            },
            synchronize_session=False,
        )
    )
    total_updated = int(pending_updated) + int(proc_updated)
    if total_updated:
        db.commit()
        logger.warning(
            "Marked %d stale ingestion task(s) for tenant '%s' (pending=%d, processing=%d).",
            total_updated,
            tenant_id,
            pending_updated,
            proc_updated,
        )
    return total_updated


def _run_heartbeat(
    task_id: str, stop_event: threading.Event, interval_seconds: float = HEARTBEAT_INTERVAL_SECONDS
) -> None:
    """
    Periodically updates updated_at timestamp in IngestionTask to indicate the worker is alive.
    If the worker crashes or the process is killed, heartbeats cease and pollers detect staleness after 600s.
    """
    while not stop_event.wait(timeout=interval_seconds):
        hb_db = SessionLocal()
        try:
            updated = (
                hb_db.query(IngestionTask)
                .filter(
                    IngestionTask.id == task_id,
                    IngestionTask.status.in_(("processing", "stale")),
                )
                .update({IngestionTask.updated_at: get_utc_now()}, synchronize_session=False)
            )
            hb_db.commit()
            if updated == 0:
                break
        except Exception as e:  # noqa: BLE001 — heartbeat daemon must survive transient DB/session errors
            logger.warning("Heartbeat update failed for task '%s': %s", task_id, e)
        finally:
            hb_db.close()


def run_background_ingest(
    task_id: str,
    tenant_id: str,
    file_path: str,
    scoped_coll: str,
    raw_coll: str,
    original_name: str,
    doc_title: str | None,
    category: str | None,
    force: bool,
    heartbeat_interval: float = HEARTBEAT_INTERVAL_SECONDS,
) -> None:
    """
    Background worker executed via FastAPI BackgroundTasks.
    Parses PDF, inserts embeddings into ChromaDB, and updates relational task status.
    """
    db = SessionLocal()
    stop_heartbeat = threading.Event()
    heartbeat_thread: threading.Thread | None = None
    try:
        existing_status = db.query(IngestionTask.status).filter(IngestionTask.id == task_id).scalar()
        if existing_status is None:
            logger.error("IngestionTask '%s' not found in database", task_id)
            return
        if existing_status == "stale":
            logger.warning(
                "Worker picking up task '%s' previously marked stale; resetting stale fields to processing.",
                task_id,
            )

        pickup_rows = (
            db.query(IngestionTask)
            .filter(
                IngestionTask.id == task_id,
                IngestionTask.status.in_(("pending", "stale")),
            )
            .update(
                {
                    IngestionTask.status: "processing",
                    IngestionTask.error_message: None,
                    IngestionTask.completed_at: None,
                    IngestionTask.updated_at: get_utc_now(),
                },
                synchronize_session=False,
            )
        )
        db.commit()
        if pickup_rows == 0:
            logger.warning("IngestionTask '%s' skipped worker pickup (current status: %s).", task_id, existing_status)
            return

        # Start periodic worker heartbeat daemon
        heartbeat_thread = threading.Thread(
            target=_run_heartbeat,
            args=(task_id, stop_heartbeat, heartbeat_interval),
            daemon=True,
            name=f"heartbeat-{task_id}",
        )
        heartbeat_thread.start()

        logger.info(
            "Starting background ingestion for task '%s' (tenant: %s, file: %s)",
            task_id,
            tenant_id,
            original_name,
        )

        try:
            result = ingest_pdf(
                file_path,
                scoped_coll,
                force=force,
                source_name=original_name,
                doc_title=doc_title,
                category=category,
                tenant_id=tenant_id,
            )
        finally:
            stop_heartbeat.set()
            if heartbeat_thread:
                heartbeat_thread.join(timeout=2.0)

        added = record_ingested_document(
            db,
            tenant_id=tenant_id,
            collection_name=raw_coll,
            filename=original_name,
            doc_title=doc_title,
            category=category,
            file_path=file_path,
            result=result,
        )

        # Atomically reconcile status to completed without relying on stale ORM attributes
        current_status = db.query(IngestionTask.status).filter(IngestionTask.id == task_id).scalar()
        if current_status == "stale":
            logger.warning(
                "Task '%s' was marked stale by poller, but worker completed successfully; reconciling status to completed.",
                task_id,
            )

        now = get_utc_now()
        db.query(IngestionTask).filter(
            IngestionTask.id == task_id,
            IngestionTask.status.in_(("processing", "stale")),
        ).update(
            {
                IngestionTask.status: "completed",
                IngestionTask.total_chunks: result.chunks_added,
                IngestionTask.completed_at: now,
                IngestionTask.updated_at: now,
                IngestionTask.error_message: None,
            },
            synchronize_session=False,
        )
        db.commit()

        # Invalidate cached queries only when new chunks were stored
        if added:
            invalidate_tenant_cache(tenant_id)

        logger.info(
            "Background ingestion completed successfully for task '%s' (%d chunks, skipped=%s)",
            task_id,
            result.chunks_added,
            result.skipped,
        )

    except Exception as e:
        logger.exception("Background ingestion failed for task '%s'", task_id)
        db.rollback()
        safe_msg = "Ingestion failed. Check server logs for details."
        err_str = str(e).lower()
        if "fitz" in err_str or "pdf" in err_str:
            safe_msg = "PDF parsing failed. The file may be corrupted or password-protected."
        elif "chromadb" in err_str or "chroma" in err_str:
            safe_msg = "Document storage error. Please retry."
        now = get_utc_now()
        db.query(IngestionTask).filter(
            IngestionTask.id == task_id,
            IngestionTask.status.in_(("pending", "processing", "stale")),
        ).update(
            {
                IngestionTask.status: "failed",
                IngestionTask.error_message: safe_msg,
                IngestionTask.completed_at: now,
                IngestionTask.updated_at: now,
            },
            synchronize_session=False,
        )
        db.commit()

    finally:
        db.close()
        # Clean up temporary uploaded file
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                logger.info("Cleaned up temp upload file: %s", file_path)
            except OSError as e:
                logger.warning("Could not remove temp file %s: %s", file_path, e)
