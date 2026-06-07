"""
In-process FAISS vector store.

A single module-level instance is shared across all requests.  Swap this
file's implementation for a persistent backend (Pinecone, Qdrant, pgvector)
without touching any other layer.
"""
from __future__ import annotations

import logging
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

_store: Optional[FAISS] = None


def get_store() -> Optional[FAISS]:
    return _store


def set_store(store: FAISS) -> None:
    global _store
    _store = store


def is_empty() -> bool:
    return _store is None


def document_count() -> int:
    if _store is None:
        return 0
    # FAISS exposes the underlying index
    return _store.index.ntotal  # type: ignore[attr-defined]
