"""
calculate — safe arithmetic expression evaluator.

Prevents arbitrary code execution by using ast.parse with a strict whitelist
of allowed node types.  Independently runnable without any API layer.
"""
from __future__ import annotations

import ast
import logging
import operator
import time
from typing import Any

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# Whitelist of AST node types we consider safe
_SAFE_NODES = frozenset(
    {
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.USub,
        ast.UAdd,
    }
)

_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _check_safe(node: ast.AST) -> None:
    """Raise ValueError if node is not in the whitelist."""
    if type(node) not in _SAFE_NODES:
        raise ValueError(f"Unsafe expression node: {type(node).__name__}")
    for child in ast.iter_child_nodes(node):
        _check_safe(child)


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise ValueError(f"Non-numeric constant: {node.value!r}")
    if isinstance(node, ast.BinOp):
        left = _eval(node.left)
        right = _eval(node.right)
        op_fn = _OPS[type(node.op)]
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("Division by zero")
        return op_fn(left, right)
    if isinstance(node, ast.UnaryOp):
        operand = _eval(node.operand)
        return _OPS[type(node.op)](operand)
    raise ValueError(f"Unexpected node type: {type(node).__name__}")


@tool
def calculate(expression: str) -> dict[str, Any]:
    """
    Safely evaluate an arithmetic expression.

    Supports: +, -, *, /, //, %, **, parentheses, integer and decimal literals.
    Does NOT support: function calls, variable names, imports, or any other Python.

    Returns a dict with keys:
        result    (float | None) — computed value, or None on error
        success   (bool)
        message   (str)          — human-readable status or error description
    """
    t0 = time.perf_counter()

    if not expression or not expression.strip():
        return {"result": None, "success": False, "message": "Empty expression."}

    expr = expression.strip()

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        logger.warning(
            "calculate: syntax error",
            extra={"tool": "calculate", "expression": expr, "error": str(exc)},
        )
        return {
            "result": None,
            "success": False,
            "message": f"Syntax error in expression: {exc}",
        }

    try:
        _check_safe(tree)
    except ValueError as exc:
        logger.warning(
            "calculate: unsafe expression",
            extra={"tool": "calculate", "expression": expr, "error": str(exc)},
        )
        return {
            "result": None,
            "success": False,
            "message": f"Unsafe expression — only arithmetic is allowed. Detail: {exc}",
        }

    try:
        result = _eval(tree)
    except ZeroDivisionError:
        return {"result": None, "success": False, "message": "Division by zero."}
    except Exception as exc:
        logger.error(
            "calculate: evaluation error",
            extra={"tool": "calculate", "expression": expr, "error": str(exc)},
        )
        return {"result": None, "success": False, "message": f"Evaluation error: {exc}"}

    latency_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "calculate completed",
        extra={
            "tool": "calculate",
            "expression": expr,
            "result": result,
            "latency_ms": round(latency_ms, 2),
        },
    )
    return {
        "result": result,
        "success": True,
        "message": f"{expr} = {result}",
    }
