"""
Route handlers.

Business logic lives in app.agent, app.tools, and app.core.
Handlers only: validate input, invoke services, format output, stream SSE.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import AsyncGenerator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.agent.graph import agent_graph
from app.api.schemas import ChatRequest, ChatResponse, IngestRequest, IngestResponse
from app.core.config import settings
from app.core.llm import get_embeddings
from app.core import vector_store as vs

router = APIRouter()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# POST /documents
# ---------------------------------------------------------------------------

@router.post("/documents", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest, http_request: Request):
    correlation_id = getattr(http_request.state, "correlation_id", str(uuid.uuid4()))
    logger.info(
        "Ingesting documents",
        extra={
            "endpoint": "POST /documents",
            "doc_count": len(request.documents),
            "correlation_id": correlation_id,
        },
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.AGENT_CHUNK_SIZE,
        chunk_overlap=settings.AGENT_CHUNK_OVERLAP,
    )
    chunks = splitter.create_documents(request.documents)

    if not chunks:
        raise HTTPException(status_code=422, detail="No non-empty chunks produced from the provided documents.")

    embeddings = get_embeddings()
    try:
        store = FAISS.from_documents(chunks, embeddings)
    except Exception as exc:
        logger.error(
            "Vector store creation failed",
            extra={"correlation_id": correlation_id, "error": str(exc)},
        )
        raise HTTPException(status_code=500, detail=f"Embedding/indexing error: {exc}") from exc

    vs.set_store(store)
    logger.info(
        "Documents ingested",
        extra={
            "endpoint": "POST /documents",
            "chunks_indexed": len(chunks),
            "correlation_id": correlation_id,
        },
    )
    return IngestResponse(count=len(request.documents), message="Documents ingested successfully")


# ---------------------------------------------------------------------------
# Shared agent invocation helper
# ---------------------------------------------------------------------------

def _invoke_agent(session_id: str, message: str, correlation_id: str) -> dict:
    """Run the agent synchronously and return a normalised result dict."""
    config = {
        "configurable": {
            "thread_id": session_id,
            "correlation_id": correlation_id,
        }
    }
    initial_state = {
        "messages": [HumanMessage(content=message)],
        "iteration": 0,
        "tool_failures": 0,
        "tools_used": [],
        "sources": [],
    }

    t0 = time.perf_counter()
    final_state = agent_graph.invoke(initial_state, config=config)
    latency_ms = (time.perf_counter() - t0) * 1000

    logger.info(
        "Agent invocation complete",
        extra={
            "session_id": session_id,
            "iterations": final_state.get("iteration", 0),
            "tools_used": final_state.get("tools_used", []),
            "latency_ms": round(latency_ms, 2),
            "correlation_id": correlation_id,
        },
    )

    # Extract last AI message as the response text
    ai_messages = [m for m in final_state["messages"] if isinstance(m, AIMessage)]
    response_text = ai_messages[-1].content if ai_messages else "No response generated."

    # Turn count = number of HumanMessages in thread so far
    turn = sum(1 for m in final_state["messages"] if isinstance(m, HumanMessage))

    return {
        "response": response_text,
        "tools_used": final_state.get("tools_used", []),
        "sources": final_state.get("sources", []),
        "turn": turn,
    }


# ---------------------------------------------------------------------------
# POST /chat
# ---------------------------------------------------------------------------

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, http_request: Request):
    correlation_id = getattr(http_request.state, "correlation_id", str(uuid.uuid4()))
    logger.info(
        "Chat request",
        extra={
            "endpoint": "POST /chat",
            "session_id": request.session_id,
            "correlation_id": correlation_id,
        },
    )

    try:
        result = await asyncio.get_event_loop().run_in_executor(
            None, _invoke_agent, request.session_id, request.message, correlation_id
        )
    except Exception as exc:
        logger.error(
            "Agent invocation error",
            extra={"session_id": request.session_id, "error": str(exc), "correlation_id": correlation_id},
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ChatResponse(
        session_id=request.session_id,
        response=result["response"],
        tools_used=result["tools_used"],
        sources=result["sources"],
        turn=result["turn"],
    )


# ---------------------------------------------------------------------------
# POST /chat/stream  (SSE)
# ---------------------------------------------------------------------------

@router.post("/chat/stream")
async def chat_stream(request: ChatRequest, http_request: Request):
    correlation_id = getattr(http_request.state, "correlation_id", str(uuid.uuid4()))
    logger.info(
        "Chat stream request",
        extra={
            "endpoint": "POST /chat/stream",
            "session_id": request.session_id,
            "correlation_id": correlation_id,
        },
    )

    async def event_stream() -> AsyncGenerator[str, None]:
        def _sse(event: str, data: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(data)}\n\n"

        config = {
            "configurable": {
                "thread_id": request.session_id,
                "correlation_id": correlation_id,
            }
        }
        initial_state = {
            "messages": [HumanMessage(content=request.message)],
            "iteration": 0,
            "tool_failures": 0,
            "tools_used": [],
            "sources": [],
        }

        tools_used: list[str] = []
        sources: list[str] = []
        response_text = ""

        try:
            async for event_type, chunk in agent_graph.astream(
                initial_state, config=config, stream_mode="updates"
            ):
                # event_type is the node name; chunk is the state delta
                if event_type == "reason":
                    msgs = chunk.get("messages", [])
                    iteration = chunk.get("iteration", 0)
                    yield _sse(
                        "progress",
                        {
                            "step": "reason",
                            "iteration": iteration,
                            "has_tool_calls": bool(
                                msgs and isinstance(msgs[-1], AIMessage) and msgs[-1].tool_calls
                            ),
                        },
                    )
                    logger.debug(
                        "SSE progress event",
                        extra={"node": "reason", "iteration": iteration, "correlation_id": correlation_id},
                    )

                elif event_type == "execute":
                    msgs = chunk.get("messages", [])
                    tu = chunk.get("tools_used", [])
                    src = chunk.get("sources", [])

                    for m in msgs:
                        if isinstance(m, ToolMessage):
                            tools_used = list({*tools_used, *tu})
                            sources = list({*sources, *src})
                            try:
                                payload = json.loads(m.content)
                            except (json.JSONDecodeError, TypeError):
                                payload = {"raw": m.content}

                            yield _sse(
                                "tool_result",
                                {
                                    "tool_call_id": m.tool_call_id,
                                    "result": payload,
                                    "tools_used_so_far": tools_used,
                                },
                            )
                            logger.debug(
                                "SSE tool_result event",
                                extra={"tool_call_id": m.tool_call_id, "correlation_id": correlation_id},
                            )

        except Exception as exc:
            logger.error(
                "Streaming agent error",
                extra={"session_id": request.session_id, "error": str(exc), "correlation_id": correlation_id},
                exc_info=True,
            )
            yield _sse(
                "error",
                {
                    "message": str(exc),
                    "recovered": False,
                    "correlation_id": correlation_id,
                },
            )
            return

        # Retrieve final answer from checkpoint
        try:
            checkpoint = agent_graph.get_state(config)
            all_msgs = checkpoint.values.get("messages", [])
            ai_msgs = [m for m in all_msgs if isinstance(m, AIMessage)]
            response_text = ai_msgs[-1].content if ai_msgs else "No response generated."
            turn = sum(1 for m in all_msgs if isinstance(m, HumanMessage))
            final_tools = checkpoint.values.get("tools_used", tools_used)
            final_sources = checkpoint.values.get("sources", sources)
        except Exception:
            turn = 1
            final_tools = tools_used
            final_sources = sources

        yield _sse(
            "final_message",
            {
                "session_id": request.session_id,
                "response": response_text,
                "tools_used": final_tools,
                "sources": final_sources,
                "turn": turn,
            },
        )
        logger.info(
            "SSE stream complete",
            extra={
                "session_id": request.session_id,
                "tools_used": final_tools,
                "correlation_id": correlation_id,
            },
        )

    return StreamingResponse(event_stream(), media_type="text/event-stream")
