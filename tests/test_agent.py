"""
Test suite for the Research Agent.

Design philosophy
-----------------
All LLM calls are mocked — tests run without any API keys.
We cover:
  1. All three tools (happy path + failure paths)
  2. Agent termination at the iteration ceiling
  3. Tool failure budget exhaustion
  4. Session isolation (two concurrent sessions must not share state)
  5. Checkpointer persistence across invocations
  6. Empty-store graceful handling
  7. calculate safety boundary (code injection attempt)

Run with:
    pytest -v
"""
from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# ---------------------------------------------------------------------------
# calculate — pure function, no mocking needed
# ---------------------------------------------------------------------------

from app.tools.calculate import calculate


class TestCalculate:
    def test_basic_arithmetic(self):
        result = calculate.invoke({"expression": "2 + 2"})
        assert result["success"] is True
        assert result["result"] == 4.0

    def test_complex_expression(self):
        result = calculate.invoke({"expression": "120 * 45"})
        assert result["success"] is True
        assert result["result"] == 5400.0

    def test_parentheses(self):
        result = calculate.invoke({"expression": "(10 + 5) * 2"})
        assert result["success"] is True
        assert result["result"] == 30.0

    def test_decimal(self):
        result = calculate.invoke({"expression": "0.1 + 0.2"})
        assert result["success"] is True
        assert abs(result["result"] - 0.3) < 1e-9

    def test_division(self):
        result = calculate.invoke({"expression": "10 / 4"})
        assert result["success"] is True
        assert result["result"] == 2.5

    def test_division_by_zero(self):
        result = calculate.invoke({"expression": "1 / 0"})
        assert result["success"] is False
        assert "zero" in result["message"].lower()

    def test_empty_expression(self):
        result = calculate.invoke({"expression": ""})
        assert result["success"] is False

    def test_unsafe_expression_function_call(self):
        """Function calls must be rejected — no arbitrary code execution."""
        result = calculate.invoke({"expression": "abs(-5)"})
        assert result["success"] is False
        assert "unsafe" in result["message"].lower() or "syntax" in result["message"].lower()

    def test_unsafe_expression_import(self):
        result = calculate.invoke({"expression": "__import__('os').system('ls')"})
        assert result["success"] is False

    def test_syntax_error(self):
        result = calculate.invoke({"expression": "2 +"})
        assert result["success"] is False
        assert "syntax" in result["message"].lower()

    def test_negative_number(self):
        result = calculate.invoke({"expression": "-5 * 3"})
        assert result["success"] is True
        assert result["result"] == -15.0


# ---------------------------------------------------------------------------
# search_documents — mocks the vector store
# ---------------------------------------------------------------------------

from app.tools.search import search_documents
from app.core import vector_store as vs


class TestSearchDocuments:
    def test_empty_store_returns_not_found(self):
        """Calling search before any documents are ingested must not crash."""
        vs._store = None  # ensure clean state
        result = search_documents.invoke({"query": "refund policy"})
        assert result["found"] is False
        assert "no documents" in result["message"].lower()

    def test_retrieval_success(self):
        """Simulate a populated store returning relevant chunks."""
        mock_store = MagicMock()
        mock_doc = MagicMock()
        mock_doc.page_content = "Customers may request a full refund within 30 days."
        mock_store.similarity_search_with_relevance_scores.return_value = [
            (mock_doc, 0.85)
        ]
        vs.set_store(mock_store)

        result = search_documents.invoke({"query": "refund window"})
        assert result["found"] is True
        assert len(result["chunks"]) == 1
        assert "30 days" in result["chunks"][0]["text"]

        vs._store = None  # cleanup

    def test_store_exception_propagates_gracefully(self):
        """A vector store error must return found=False, not raise."""
        mock_store = MagicMock()
        mock_store.similarity_search_with_relevance_scores.side_effect = RuntimeError("DB error")
        vs.set_store(mock_store)

        result = search_documents.invoke({"query": "anything"})
        assert result["found"] is False
        assert "error" in result["message"].lower()

        vs._store = None  # cleanup


# ---------------------------------------------------------------------------
# summarize — mocks the LLM
# ---------------------------------------------------------------------------

from app.tools.summarize import summarize


class TestSummarize:
    @patch("app.tools.summarize.get_llm")
    def test_successful_summary(self, mock_get_llm):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="This is a concise summary.")
        mock_get_llm.return_value = mock_llm

        result = summarize.invoke({"content": "Long text about refund policies..."})
        assert result["success"] is True
        assert result["summary"] == "This is a concise summary."

    @patch("app.tools.summarize.get_llm")
    def test_llm_failure_returns_error(self, mock_get_llm):
        """LLM errors must return success=False, not propagate exceptions."""
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = ConnectionError("API unreachable")
        mock_get_llm.return_value = mock_llm

        result = summarize.invoke({"content": "Some content"})
        assert result["success"] is False
        assert "failed" in result["message"].lower()

    @patch("app.tools.summarize.get_llm")
    def test_malformed_llm_output(self, mock_get_llm):
        """Empty string from LLM must be caught and reported."""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="")
        mock_get_llm.return_value = mock_llm

        result = summarize.invoke({"content": "Some content"})
        assert result["success"] is False

    def test_empty_content(self):
        result = summarize.invoke({"content": ""})
        assert result["success"] is False
        assert "no content" in result["message"].lower()


# ---------------------------------------------------------------------------
# Agent graph — iteration ceiling and tool failure budget
# ---------------------------------------------------------------------------

from langgraph.checkpoint.memory import MemorySaver
from app.agent.graph import build_graph, AgentState


def _make_tool_call_message(tool_name: str, args: dict, call_id: str = "tc_1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"id": call_id, "name": tool_name, "args": args}],
    )


def _infinite_tool_call_side_effect(tool_name: str, args: dict):
    """Returns a side_effect function that emits tool calls with unique IDs."""
    import itertools
    counter = itertools.count(1)

    def _make(*a, **kw):
        n = next(counter)
        return AIMessage(
            content="",
            tool_calls=[{"id": f"tc_{n}", "name": tool_name, "args": args}],
        )

    return _make


class TestAgentTermination:
    @patch("app.agent.graph.get_llm")
    def test_iteration_ceiling(self, mock_get_llm):
        """
        Agent must stop and emit a structured response when it exceeds
        AGENT_MAX_ITERATIONS, not loop forever.
        """
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.side_effect = _infinite_tool_call_side_effect(
            "calculate", {"expression": "1 + 1"}
        )
        mock_get_llm.return_value = mock_llm

        mock_settings = MagicMock()
        mock_settings.AGENT_MAX_ITERATIONS = 3
        mock_settings.AGENT_TOOL_FAILURE_BUDGET = 99

        checkpointer = MemorySaver()
        with patch("app.agent.graph._get_settings", return_value=mock_settings):
            graph = build_graph(checkpointer=checkpointer)
            state = graph.invoke(
                {
                    "messages": [HumanMessage(content="keep going")],
                    "iteration": 0,
                    "tool_failures": 0,
                    "tools_used": [],
                    "sources": [],
                },
                config={"configurable": {"thread_id": "ceiling-test"}},
            )

        ai_messages = [m for m in state["messages"] if isinstance(m, AIMessage)]
        final_text = ai_messages[-1].content
        assert len(final_text) > 10
        assert state["iteration"] >= 3

    @patch("app.agent.graph.get_llm")
    def test_tool_failure_budget(self, mock_get_llm):
        """
        When accumulated tool failures reach AGENT_TOOL_FAILURE_BUDGET, the agent
        must stop and return a structured error message rather than looping.

        We trigger failures by requesting an unknown tool — the execute node
        increments tool_failures and returns a ToolMessage with an error payload.
        On the next reason call the budget guard fires.
        """
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.side_effect = _infinite_tool_call_side_effect(
            "nonexistent_tool", {"expression": "bad!!"}
        )
        mock_get_llm.return_value = mock_llm

        mock_settings = MagicMock()
        mock_settings.AGENT_MAX_ITERATIONS = 50
        mock_settings.AGENT_TOOL_FAILURE_BUDGET = 1

        checkpointer = MemorySaver()
        with patch("app.agent.graph._get_settings", return_value=mock_settings):
            graph = build_graph(checkpointer=checkpointer)
            state = graph.invoke(
                {
                    "messages": [HumanMessage(content="compute something")],
                    "iteration": 0,
                    "tool_failures": 0,
                    "tools_used": [],
                    "sources": [],
                },
                config={"configurable": {"thread_id": "budget-test"}},
            )

        # The agent must have emitted the budget-exhausted message
        ai_messages = [m for m in state["messages"] if isinstance(m, AIMessage)]
        assert any("error" in m.content.lower() or "tool" in m.content.lower() for m in ai_messages)
        # And it must have stopped well before the iteration ceiling
        assert state["iteration"] < 50


# ---------------------------------------------------------------------------
# Session isolation — two threads must not bleed state
# ---------------------------------------------------------------------------

class TestSessionIsolation:
    @patch("app.agent.graph.get_llm")
    def test_two_sessions_are_independent(self, mock_get_llm):
        """
        Messages sent in session A must not appear in session B's history.
        """
        responses = iter(
            [
                AIMessage(content="Session A response"),
                AIMessage(content="Session B response"),
            ]
        )

        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.side_effect = lambda msgs, *a, **kw: next(responses)
        mock_get_llm.return_value = mock_llm

        checkpointer = MemorySaver()
        graph = build_graph(checkpointer=checkpointer)

        base_state = {
            "iteration": 0,
            "tool_failures": 0,
            "tools_used": [],
            "sources": [],
        }

        state_a = graph.invoke(
            {**base_state, "messages": [HumanMessage(content="Hello from A")]},
            config={"configurable": {"thread_id": "session-a"}},
        )
        state_b = graph.invoke(
            {**base_state, "messages": [HumanMessage(content="Hello from B")]},
            config={"configurable": {"thread_id": "session-b"}},
        )

        msgs_a = [m.content for m in state_a["messages"] if isinstance(m, HumanMessage)]
        msgs_b = [m.content for m in state_b["messages"] if isinstance(m, HumanMessage)]

        assert "Hello from A" in msgs_a
        assert "Hello from B" not in msgs_a
        assert "Hello from B" in msgs_b
        assert "Hello from A" not in msgs_b


# ---------------------------------------------------------------------------
# Checkpointer persistence — state survives across invocations
# ---------------------------------------------------------------------------

class TestCheckpointer:
    @patch("app.agent.graph.get_llm")
    def test_turn_count_increments(self, mock_get_llm):
        """
        Two sequential invocations on the same thread should accumulate
        message history — the second invocation sees prior messages.
        """
        call_count = 0

        def _respond(msgs, *a, **kw):
            nonlocal call_count
            call_count += 1
            return AIMessage(content=f"Turn {call_count}")

        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.side_effect = _respond
        mock_get_llm.return_value = mock_llm

        checkpointer = MemorySaver()
        graph = build_graph(checkpointer=checkpointer)
        thread = "persist-test"
        base = {"iteration": 0, "tool_failures": 0, "tools_used": [], "sources": []}

        graph.invoke(
            {**base, "messages": [HumanMessage(content="First")]},
            config={"configurable": {"thread_id": thread}},
        )
        state2 = graph.invoke(
            {**base, "messages": [HumanMessage(content="Second")]},
            config={"configurable": {"thread_id": thread}},
        )

        human_msgs = [m for m in state2["messages"] if isinstance(m, HumanMessage)]
        # Both turns should be in the checkpoint
        assert len(human_msgs) >= 2

    @patch("app.agent.graph.get_llm")
    def test_checkpointer_injectable(self, mock_get_llm):
        """build_graph must accept any checkpointer without touching graph code."""
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.return_value = AIMessage(content="ok")
        mock_get_llm.return_value = mock_llm

        custom_checkpointer = MemorySaver()
        graph = build_graph(checkpointer=custom_checkpointer)
        # Graph compiles successfully with a custom checkpointer
        assert graph is not None
