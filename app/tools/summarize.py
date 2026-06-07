"""
summarize — LLM-based summarisation grounded in retrieved content.

Independently runnable: can be imported and called without any API layer.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from app.core.llm import get_llm

logger = logging.getLogger(__name__)

_SYSTEM = (
    "You are a precise summarisation assistant. "
    "Summarise ONLY the content provided in the user message. "
    "Do not add facts, inferences, or information not present in the source text. "
    "If the content is too sparse to summarise meaningfully, say so explicitly."
)


@tool
def summarize(content: str) -> dict[str, Any]:
    """
    Summarise the supplied text using an LLM.

    Args:
        content: The text to summarise (should come from search_documents chunks).

    Returns a dict with keys:
        summary  (str)   — the generated summary
        success  (bool)  — whether summarisation succeeded
        message  (str)   — status line
    """
    if not content or not content.strip():
        return {
            "summary": "",
            "success": False,
            "message": "No content provided to summarise.",
        }

    t0 = time.perf_counter()
    llm = get_llm()

    try:
        response = llm.invoke(
            [
                SystemMessage(content=_SYSTEM),
                HumanMessage(content=f"Please summarise the following:\n\n{content}"),
            ]
        )
        summary = response.content  # type: ignore[union-attr]

        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("LLM returned empty or non-string content")

    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000
        logger.error(
            "summarize tool failed",
            extra={"tool": "summarize", "error": str(exc), "latency_ms": round(latency_ms, 2)},
        )
        return {
            "summary": "",
            "success": False,
            "message": f"Summarisation failed: {exc}",
        }

    latency_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "summarize completed",
        extra={
            "tool": "summarize",
            "input_chars": len(content),
            "output_chars": len(summary),
            "latency_ms": round(latency_ms, 2),
        },
    )

    return {
        "summary": summary,
        "success": True,
        "message": "Summary generated successfully.",
    }
