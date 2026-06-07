"""
Research Agent — LangGraph StateGraph implementation.

Graph layout
============

    [START]
       │
       ▼
    ┌──────────┐
    │  reason  │  ← LLM decides what to do next
    └──────────┘
         │
    ┌────┴─────────────┐
    │                  │
    ▼                  ▼
 [tool_call?]      [END — final answer]
    │
    ▼
 ┌──────────┐
 │ execute  │  ← runs the requested tool
 └──────────┘
    │
    └──────► [reason]   (loop until done or ceiling hit)

Termination conditions
----------------------
1. LLM emits no tool call  → END
2. Iteration count reaches AGENT_MAX_ITERATIONS  → END (structured timeout response)
3. Accumulated tool failures reach AGENT_TOOL_FAILURE_BUDGET  → END (structured error)

State
-----
Only fields the graph genuinely needs across turns are stored.  Message history
is managed by LangGraph's add_messages reducer.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Annotated, Any, Optional

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from app.core.config import settings
from app.core.llm import get_llm
from app.tools import ALL_TOOLS


def _get_settings():
    """Thin wrapper so tests can patch settings without touching the lru_cache."""
    return settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    iteration: int
    tool_failures: int
    tools_used: list[str]
    sources: list[str]


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def _build_reason_node(llm_with_tools):
    """Return the 'reason' node function."""

    def reason(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        correlation_id = config.get("configurable", {}).get("correlation_id", "-")
        iteration = state["iteration"] + 1
        logger.info(
            "Agent reason node",
            extra={"node": "reason", "iteration": iteration, "correlation_id": correlation_id},
        )

        # Hard ceiling check — read at call time so tests can patch _get_settings
        _s = _get_settings()
        if iteration > _s.AGENT_MAX_ITERATIONS:
            logger.warning(
                "Agent hit iteration ceiling",
                extra={"node": "reason", "iteration": iteration, "max": _s.AGENT_MAX_ITERATIONS, "correlation_id": correlation_id},
            )
            ceiling_msg = AIMessage(
                content=(
                    f"I was unable to complete the task within the allowed "
                    f"{_s.AGENT_MAX_ITERATIONS} steps. Please try a more specific query."
                )
            )
            return {"messages": [ceiling_msg], "iteration": iteration}

        # Tool failure budget check — read at call time
        if state["tool_failures"] >= _s.AGENT_TOOL_FAILURE_BUDGET:
            logger.warning(
                "Agent exhausted tool failure budget",
                extra={"node": "reason", "tool_failures": state["tool_failures"], "correlation_id": correlation_id},
            )
            budget_msg = AIMessage(
                content=(
                    "Too many tool errors occurred during this request. "
                    "I cannot produce a reliable answer at this time."
                )
            )
            return {"messages": [budget_msg], "iteration": iteration}

        response = llm_with_tools.invoke(state["messages"], config)
        return {"messages": [response], "iteration": iteration}

    return reason


def execute(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Execute whatever tool the LLM requested."""
    correlation_id = config.get("configurable", {}).get("correlation_id", "-")
    last = state["messages"][-1]

    if not isinstance(last, AIMessage) or not last.tool_calls:
        # Nothing to execute — shouldn't reach here, but be safe
        return {}

    tool_map = {t.name: t for t in ALL_TOOLS}
    tool_messages: list[ToolMessage] = []
    new_tools_used = list(state["tools_used"])
    new_sources = list(state["sources"])
    failures = state["tool_failures"]

    for tc in last.tool_calls:
        tool_name = tc["name"]
        tool_args = tc["args"]
        t0 = time.perf_counter()

        logger.info(
            "Tool execution start",
            extra={
                "node": "execute",
                "tool": tool_name,
                "args": tool_args,
                "correlation_id": correlation_id,
            },
        )

        if tool_name not in tool_map:
            latency_ms = (time.perf_counter() - t0) * 1000
            logger.error(
                "Unknown tool requested",
                extra={"node": "execute", "tool": tool_name, "correlation_id": correlation_id},
            )
            failures += 1
            tool_messages.append(
                ToolMessage(
                    content=json.dumps({"error": f"Unknown tool: {tool_name}"}),
                    tool_call_id=tc["id"],
                )
            )
            continue

        try:
            result = tool_map[tool_name].invoke(tool_args)
            latency_ms = (time.perf_counter() - t0) * 1000
            logger.info(
                "Tool execution complete",
                extra={
                    "node": "execute",
                    "tool": tool_name,
                    "latency_ms": round(latency_ms, 2),
                    "correlation_id": correlation_id,
                },
            )

            if tool_name not in new_tools_used:
                new_tools_used.append(tool_name)

            # Harvest source excerpts from search results
            if isinstance(result, dict) and "chunks" in result:
                for chunk in result["chunks"]:
                    text = chunk.get("text", "")
                    if text and text not in new_sources:
                        new_sources.append(text)

            tool_messages.append(
                ToolMessage(
                    content=json.dumps(result, default=str),
                    tool_call_id=tc["id"],
                )
            )

        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000
            failures += 1
            logger.error(
                "Tool execution failed",
                extra={
                    "node": "execute",
                    "tool": tool_name,
                    "error": str(exc),
                    "latency_ms": round(latency_ms, 2),
                    "correlation_id": correlation_id,
                },
            )
            tool_messages.append(
                ToolMessage(
                    content=json.dumps({"error": str(exc)}),
                    tool_call_id=tc["id"],
                )
            )

    return {
        "messages": tool_messages,
        "tools_used": new_tools_used,
        "sources": new_sources,
        "tool_failures": failures,
    }


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def _should_continue(state: AgentState) -> str:
    """Route to 'execute' if the last message has tool calls, else END."""
    last = state["messages"][-1]

    # Ceiling or budget already hit → reason node emitted a plain AIMessage
    if not isinstance(last, AIMessage) or not getattr(last, "tool_calls", None):
        return END

    return "execute"


# ---------------------------------------------------------------------------
# Graph factory
# ---------------------------------------------------------------------------

def build_graph(checkpointer=None) -> Any:
    """
    Compile and return the agent graph.

    checkpointer: injectable — pass MemorySaver() for in-process persistence,
                  or any LangGraph-compatible checkpointer for durability.
    """
    llm = get_llm()
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    reason_node = _build_reason_node(llm_with_tools)

    builder = StateGraph(AgentState)
    builder.add_node("reason", reason_node)
    builder.add_node("execute", execute)

    builder.add_edge(START, "reason")
    builder.add_conditional_edges("reason", _should_continue, {"execute": "execute", END: END})
    builder.add_edge("execute", "reason")

    return builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Module-level compiled graph (with MemorySaver) — lazily initialised
# ---------------------------------------------------------------------------

_checkpointer = MemorySaver()
_agent_graph = None


def _get_agent_graph():
    """Return the shared agent graph, building it on first call."""
    global _agent_graph
    if _agent_graph is None:
        _agent_graph = build_graph(checkpointer=_checkpointer)
    return _agent_graph


class _LazyGraph:
    """Proxy that delegates all attribute access to the lazily-built graph."""

    def __getattr__(self, name):
        return getattr(_get_agent_graph(), name)

    def invoke(self, *args, **kwargs):
        return _get_agent_graph().invoke(*args, **kwargs)

    async def astream(self, *args, **kwargs):
        async for item in _get_agent_graph().astream(*args, **kwargs):
            yield item

    def get_state(self, *args, **kwargs):
        return _get_agent_graph().get_state(*args, **kwargs)


agent_graph = _LazyGraph()
