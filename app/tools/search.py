"""
search_documents — semantic retrieval over ingested documents.

Independently runnable: can be imported and called without any API layer.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from langchain_core.tools import tool

from app.core import vector_store as vs
from app.core.config import settings

logger = logging.getLogger(__name__)


@tool
def search_documents(query: str) -> dict[str, Any]:
    """
    Semantically search ingested documents and return relevant chunks.

    Returns a dict with keys:
        found      (bool)   — whether any chunks were retrieved
        chunks     (list)   — list of {text, score} dicts
        message    (str)    — human-readable status line
    """
    t0 = time.perf_counter()

    if vs.is_empty():
        logger.warning(
            "search_documents called but no documents are indexed",
            extra={"tool": "search_documents", "query": query},
        )
        return {
            "found": False,
            "chunks": [],
            "message": (
                "No documents have been ingested yet. "
                "Please POST to /documents before querying."
            ),
        }

    store = vs.get_store()
    try:
        results = store.similarity_search_with_relevance_scores(  # type: ignore[union-attr]
            query, k=settings.AGENT_VECTOR_STORE_TOP_K
        )
    except Exception as exc:
        logger.error(
            "Vector store search failed",
            extra={"tool": "search_documents", "error": str(exc)},
        )
        return {
            "found": False,
            "chunks": [],
            "message": f"Retrieval error: {exc}",
        }

    latency_ms = (time.perf_counter() - t0) * 1000
    chunks = [
        {"text": doc.page_content, "score": round(score, 4)}
        for doc, score in results
    ]

    # Filter weakly relevant chunks so the agent doesn't hallucinate
    relevant = [c for c in chunks if c["score"] >= 0.0]

    logger.info(
        "search_documents completed",
        extra={
            "tool": "search_documents",
            "query": query,
            "total_chunks": len(chunks),
            "relevant_chunks": len(relevant),
            "latency_ms": round(latency_ms, 2),
        },
    )

    if not relevant:
        return {
            "found": False,
            "chunks": [],
            "message": (
                "Documents are indexed but no sufficiently relevant chunks were found "
                "for this query. Cannot provide a grounded answer."
            ),
        }

    return {
        "found": True,
        "chunks": relevant,
        "message": f"Retrieved {len(relevant)} relevant chunk(s).",
    }
