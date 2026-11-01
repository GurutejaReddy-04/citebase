"""
BM25Okapi sparse keyword retrieval.

Indexes are rebuilt on ingestion to eliminate incremental index drift, keeping
keyword scoring deterministic without SQLite FTS overhead.
Serialized safely via JSON with atomic file replacement to eliminate pickle vulnerabilities.
"""

import contextlib
import json
import logging
import os
import re
import tempfile
import threading
from typing import Any

import rank_bm25
from chroma import get_chroma_client
from config import BM25_PATH

logger = logging.getLogger(__name__)

# In-memory cache of loaded BM25 indexes: collection_name -> {"bm25": BM25Okapi, "chunks": [...], "metadatas": [...]}
_INDEX_CACHE: dict[str, dict[str, Any]] = {}
_CACHE_LOCK = threading.Lock()
_COLLECTION_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_MAP_LOCK = threading.Lock()

# Tokenizer pattern for alphanumeric tokens, acronyms, and codes
_TOKEN_PATTERN = re.compile(r"\b\w+\b")


def _get_collection_lock(collection_name: str) -> threading.RLock:
    """Return the per-collection RLock serializing BM25 disk and cache mutations."""
    with _LOCKS_MAP_LOCK:
        lock = _COLLECTION_LOCKS.get(collection_name)
        if lock is None:
            lock = threading.RLock()
            _COLLECTION_LOCKS[collection_name] = lock
        return lock


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric tokens for BM25 matching."""
    return _TOKEN_PATTERN.findall(text.lower())


def get_bm25_paths(collection_name: str) -> tuple[str, str]:
    """Return the (json_path, pkl_path) tuple under BM25_PATH for collection_name."""
    return (
        os.path.join(BM25_PATH, f"{collection_name}_bm25.json"),
        os.path.join(BM25_PATH, f"{collection_name}_bm25.pkl"),
    )


def _get_index_file_path(collection_name: str) -> str:
    """Ensure BM25_PATH exists and return the JSON index file path for collection_name."""
    os.makedirs(BM25_PATH, exist_ok=True)
    return get_bm25_paths(collection_name)[0]


def build_and_save_bm25_index(
    collection_name: str,
    chunks: list[str],
    metadatas: list[dict[str, Any]],
    tenant_id: str | None = None,
) -> None:
    """
    Build a BM25Okapi index from all chunks in a collection and persist to disk via atomic JSON.
    """
    if not chunks:
        logger.warning("No chunks provided to build BM25 index for collection '%s'", collection_name)
        return

    tokenized_corpus = [tokenize(chunk) for chunk in chunks]
    bm25 = rank_bm25.BM25Okapi(tokenized_corpus)

    corpus_chunk_ids = [m.get("chunk_id", f"{m.get('source', 'chunk')}_idx{i}") for i, m in enumerate(metadatas)]
    doc_freqs = [dict(df) for df in bm25.doc_freqs]

    index_json_data = {
        "tenant_id": tenant_id,
        "doc_freqs": doc_freqs,
        "corpus_chunk_ids": corpus_chunk_ids,
        "avgdl": float(bm25.avgdl),
        "corpus_size": int(bm25.corpus_size),
        "chunks": chunks,
        "metadatas": metadatas,
    }

    index_runtime_data = {
        "bm25": bm25,
        "chunks": chunks,
        "metadatas": metadatas,
    }

    with _get_collection_lock(collection_name):
        file_path = _get_index_file_path(collection_name)
        dir_name = os.path.dirname(file_path) or "."
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=dir_name, delete=False, suffix=".tmp"
            ) as tmp:
                json.dump(index_json_data, tmp)
                tmp_path = tmp.name
            os.replace(tmp_path, file_path)
        except Exception:
            if tmp_path and os.path.exists(tmp_path):
                with contextlib.suppress(OSError):
                    os.remove(tmp_path)
            raise

        with _CACHE_LOCK:
            _INDEX_CACHE[collection_name] = index_runtime_data

    logger.info(
        "Built and atomically persisted JSON BM25 index for collection '%s' (%d chunks) -> '%s'",
        collection_name,
        len(chunks),
        file_path,
    )


def rebuild_bm25_from_chroma(collection_name: str) -> bool:
    """
    Pull all documents and metadata from ChromaDB for collection_name and rebuild BM25.
    """
    with _get_collection_lock(collection_name):
        client = get_chroma_client()
        try:
            coll = client.get_collection(collection_name)
        except Exception:  # noqa: BLE001 — ChromaDB client may raise NotFoundError, ValueError, or transport errors
            logger.warning("Collection '%s' does not exist in ChromaDB; cannot rebuild BM25", collection_name)
            return False

        tenant_id = (coll.metadata or {}).get("tenant_id")
        include_fields: list[Any] = ["documents", "metadatas"]
        records = coll.get(include=include_fields)
        documents = records.get("documents") or []
        raw_metadatas = records.get("metadatas") or []

        if not documents:
            logger.warning("No documents found in collection '%s' to build BM25", collection_name)
            return False

        metadatas = [dict(m) for m in raw_metadatas]
        build_and_save_bm25_index(collection_name, documents, metadatas, tenant_id=tenant_id)
        return True


def load_bm25_index(collection_name: str) -> dict[str, Any] | None:
    """
    Retrieve BM25 index for collection_name from cache, JSON file, or rebuild from Chroma.
    Removes any legacy pickle files safely without deserializing them.
    """
    with _CACHE_LOCK:
        if collection_name in _INDEX_CACHE:
            return _INDEX_CACHE[collection_name]

    with _get_collection_lock(collection_name):
        with _CACHE_LOCK:
            if collection_name in _INDEX_CACHE:
                return _INDEX_CACHE[collection_name]

        file_path = _get_index_file_path(collection_name)
        _, legacy_pkl_path = get_bm25_paths(collection_name)

        # Safely remove any stale legacy .pkl file without deserializing untrusted binary
        if os.path.exists(legacy_pkl_path):
            try:
                os.remove(legacy_pkl_path)
                logger.info("Removed legacy pickle file '%s'", legacy_pkl_path)
            except OSError as e:
                logger.debug("Could not remove legacy pickle file '%s': %s", legacy_pkl_path, e)

        if os.path.exists(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    raw_data = json.load(f)

                if (
                    not isinstance(raw_data, dict)
                    or "chunks" not in raw_data
                    or "metadatas" not in raw_data
                    or "avgdl" not in raw_data
                ):
                    raise ValueError("BM25 index JSON file schema invalid")

                chunks = raw_data["chunks"]
                metadatas = raw_data["metadatas"]
                tokenized_corpus = [tokenize(chunk) for chunk in chunks]
                bm25 = rank_bm25.BM25Okapi(tokenized_corpus)

                index_data = {
                    "bm25": bm25,
                    "chunks": chunks,
                    "metadatas": metadatas,
                }
                with _CACHE_LOCK:
                    _INDEX_CACHE[collection_name] = index_data
                return index_data
            except Exception:
                logger.exception("Failed to load BM25 index from '%s', attempting rebuild from ChromaDB", file_path)

        # If file not present or failed to load, rebuild from Chroma
        if rebuild_bm25_from_chroma(collection_name):
            with _CACHE_LOCK:
                return _INDEX_CACHE.get(collection_name)

        return None


def search_bm25(
    query: str,
    collection_name: str,
    top_k: int = 20,
    filters: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Perform BM25 sparse keyword search across the collection.

    Returns a list of matching candidates sorted by BM25 score.
    """
    index_data = load_bm25_index(collection_name)
    if not index_data:
        logger.warning("No BM25 index available for collection '%s'", collection_name)
        return []

    bm25 = index_data["bm25"]
    chunks = index_data["chunks"]
    metadatas = index_data["metadatas"]

    tokenized_query = tokenize(query)
    if not tokenized_query:
        return []

    scores = bm25.get_scores(tokenized_query)

    scored_items = []
    for idx, score in enumerate(scores):
        if score <= 0.0:
            continue

        meta = metadatas[idx] if idx < len(metadatas) else {}

        # Apply metadata filters if specified
        if filters:
            match = True
            for k, v in filters.items():
                meta_val = meta.get(k)
                if isinstance(v, str) and isinstance(meta_val, str):
                    if meta_val.strip().lower() != v.strip().lower():
                        match = False
                        break
                elif meta_val != v:
                    match = False
                    break
            if not match:
                continue

        scored_items.append((score, idx))

    # Sort descending by score
    scored_items.sort(key=lambda x: x[0], reverse=True)
    top_items = scored_items[:top_k]

    results = []
    for rank, (score, idx) in enumerate(top_items, start=1):
        meta = metadatas[idx] if idx < len(metadatas) else {}
        results.append(
            {
                "content": chunks[idx],
                "page": meta.get("page"),
                "source": meta.get("source"),
                "doc_title": meta.get("doc_title", meta.get("source")),
                "category": meta.get("category", "uncategorized"),
                "upload_date": meta.get("upload_date", ""),
                "section": meta.get("section", "General"),
                "breadcrumb": meta.get("breadcrumb", "General"),
                "chunk_id": meta.get("chunk_id", f"{meta.get('source', '')}_idx{idx}"),
                "bm25_score": round(float(score), 4),
                "bm25_rank": rank,
            }
        )

    logger.info("BM25 retrieved %d candidates for query '%s' in collection '%s'", len(results), query, collection_name)
    return results


def delete_bm25_index(collection_name: str) -> bool:
    """
    Delete the BM25 index files (.json and legacy .pkl) and clear from in-memory cache.
    Raises OSError if a file exists on disk but cannot be deleted.
    Returns True if an index file was removed or cache was cleared; False otherwise.
    """
    with _get_collection_lock(collection_name):
        with _CACHE_LOCK:
            was_in_cache = _INDEX_CACHE.pop(collection_name, None) is not None

        deleted_file = False
        for file_path in get_bm25_paths(collection_name):
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                    deleted_file = True
                    logger.info("Deleted BM25 index file '%s'", file_path)
                except Exception as e:
                    logger.exception("Failed to delete BM25 index file '%s'", file_path)
                    raise OSError(f"Failed to delete BM25 file '{file_path}': {e}") from e

        return was_in_cache or deleted_file


def inspect_bm25_sidecar(collection_name: str) -> tuple[bool, bool, str | None]:
    """
    Atomically inspect persistent BM25 sidecar files under the collection lock.

    Returns (json_exists, pkl_exists, tenant_id), extracting tenant_id from JSON
    metadata only and NEVER deserializing pickle files.
    """
    with _get_collection_lock(collection_name):
        json_path, pkl_path = get_bm25_paths(collection_name)
        json_exists = os.path.exists(json_path)
        pkl_exists = os.path.exists(pkl_path)
        tenant_id: str | None = None
        if json_exists:
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                tid = data.get("tenant_id")
                if tid:
                    tenant_id = str(tid)
                else:
                    for m in data.get("metadatas", []):
                        if isinstance(m, dict) and m.get("tenant_id"):
                            tenant_id = str(m["tenant_id"])
                            break
            except (OSError, ValueError, TypeError, AttributeError):
                tenant_id = None

        return json_exists, pkl_exists, tenant_id
