"""Shared thread-safe singleton for HuggingFace sentence-transformer embeddings."""

import threading

from config import EMBEDDING_MODEL
from langchain_community.embeddings import HuggingFaceEmbeddings

_EMBEDDINGS_INSTANCE: HuggingFaceEmbeddings | None = None
_EMBEDDINGS_LOCK = threading.Lock()


def get_embeddings() -> HuggingFaceEmbeddings:
    """Return the process-wide singleton HuggingFaceEmbeddings instance."""
    global _EMBEDDINGS_INSTANCE
    if _EMBEDDINGS_INSTANCE is None:
        with _EMBEDDINGS_LOCK:
            if _EMBEDDINGS_INSTANCE is None:
                _EMBEDDINGS_INSTANCE = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _EMBEDDINGS_INSTANCE
