"""Safe AST-based mathematical expression evaluator for Dakota responses and derived targets.

Strictly whitelists arithmetic operators, numeric constants, dotted metric identifiers
(resolved against a flat numeric mapping), and safe math functions. Never executes arbitrary
Python code, imports, attribute traversal on objects, subscripts, lambdas, or comprehensions.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Collection, Mapping
from typing import Any


def _fn_abs(x: float) -> float:
    return abs(float(x))


def _fn_min(*args: float) -> float:
    return float(min(args))


def _fn_max(*args: float) -> float:
    return float(max(args))


def _fn_sqrt(x: float) -> float:
    return math.sqrt(float(x))


def _fn_log(x: float) -> float:
    return math.log(float(x))


def _fn_log10(x: float) -> float:
    return math.log10(float(x))


def _fn_exp(x: float) -> float:
    return math.exp(float(x))


def _fn_sin(x: float) -> float:
    return math.sin(float(x))


def _fn_cos(x: float) -> float:
    return math.cos(float(x))


def _fn_tan(x: float) -> float:
    return math.tan(float(x))


def _fn_pow(x: float, y: float) -> float:
    return float(math.pow(float(x), float(y)))


def _fn_clip(x: float, lo: float, hi: float) -> float:
    return float(max(float(lo), min(float(hi), float(x))))


_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "abs": _fn_abs,
    "min": _fn_min,
    "max": _fn_max,
    "sqrt": _fn_sqrt,
    "log": _fn_log,
    "log10": _fn_log10,
    "exp": _fn_exp,
    "sin": _fn_sin,
    "cos": _fn_cos,
    "tan": _fn_tan,
    "pow": _fn_pow,
    "clip": _fn_clip,
}

_SAFE_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
    ast.Mod: lambda a, b: a % b,
}

_SAFE_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


def _flatten_attr_name(node: ast.AST) -> str | None:
    """Resolve `a.b.c` AST attribute chains to a dotted string, rejecting dunders."""
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        if cur.attr.startswith("_"):
            return None
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        if cur.id.startswith("_"):
            return None
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _parse_expr(expr: str) -> ast.Expression:
    src = str(expr).strip()
    if not src:
        raise ValueError("Expression cannot be empty.")
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid syntax in expression {expr!r}: {exc.msg}") from exc
    return tree


def _collect_and_validate(node: ast.AST, refs: list[str]) -> None:
    if isinstance(node, ast.Expression):
        _collect_and_validate(node.body, refs)
        return
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(
                f"Disallowed literal constant in expression: {node.value!r} (only int/float allowed)."
            )
        return
    if isinstance(node, ast.Name):
        if node.id.startswith("_"):
            raise ValueError(f"Disallowed private/dunder identifier in expression: {node.id!r}.")
        refs.append(node.id)
        return
    if isinstance(node, ast.Attribute):
        dotted = _flatten_attr_name(node)
        if dotted is None:
            raise ValueError("Disallowed attribute access (private/dynamic) in expression.")
        refs.append(dotted)
        return
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _SAFE_BINOPS:
            raise ValueError(f"Disallowed binary operator in expression: {type(node.op).__name__}.")
        _collect_and_validate(node.left, refs)
        _collect_and_validate(node.right, refs)
        return
    if isinstance(node, ast.UnaryOp):
        if type(node.op) not in _SAFE_UNARYOPS:
            raise ValueError(f"Disallowed unary operator in expression: {type(node.op).__name__}.")
        _collect_and_validate(node.operand, refs)
        return
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
            func_repr = ast.dump(node.func)
            raise ValueError(
                f"Disallowed function call in expression: {func_repr}. "
                f"Allowed functions: {sorted(_SAFE_FUNCS)}."
            )
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed in safe expressions.")
        for arg in node.args:
            _collect_and_validate(arg, refs)
        return
    raise ValueError(f"Disallowed expression construct: {type(node).__name__}.")


def validate_safe_expression(
    expr: str,
    allowed_names: Collection[str] | None = None,
) -> tuple[str, ...]:
    """Validate an expression AST and return referenced variable/metric names.

    If `allowed_names` is provided, every referenced identifier must be in `allowed_names`.
    """
    tree = _parse_expr(expr)
    refs: list[str] = []
    _collect_and_validate(tree, refs)
    unique_refs = tuple(dict.fromkeys(refs))
    if allowed_names is not None:
        allowed_set = set(allowed_names)
        missing = [r for r in unique_refs if r not in allowed_set]
        if missing:
            raise ValueError(
                f"Unknown identifier(s) {missing} in expression {expr!r}."
            )
    return unique_refs


def _eval_node(node: ast.AST, env: Mapping[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant: {node.value!r}.")
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id.startswith("_"):
            raise ValueError(f"Disallowed identifier: {node.id!r}.")
        if node.id not in env:
            raise KeyError(f"Variable or metric '{node.id}' not found in evaluation context.")
        val = float(env[node.id])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite value for '{node.id}': {val}.")
        return val
    if isinstance(node, ast.Attribute):
        dotted = _flatten_attr_name(node)
        if dotted is None:
            raise ValueError("Disallowed attribute access in expression.")
        if dotted not in env:
            raise KeyError(f"Variable or metric '{dotted}' not found in evaluation context.")
        val = float(env[dotted])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite value for '{dotted}': {val}.")
        return val
    if isinstance(node, ast.BinOp):
        op_fn = _SAFE_BINOPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}.")
        return float(op_fn(_eval_node(node.left, env), _eval_node(node.right, env)))
    if isinstance(node, ast.UnaryOp):
        u_fn = _SAFE_UNARYOPS.get(type(node.op))
        if u_fn is None:
            raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}.")
        return float(u_fn(_eval_node(node.operand, env)))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
            raise ValueError("Disallowed function call in expression.")
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed in safe expressions.")
        args = [_eval_node(a, env) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError(f"Disallowed expression construct: {type(node).__name__}.")


def evaluate_safe_expression(expr: str, env: Mapping[str, Any]) -> float:
    """Safely evaluate `expr` against numeric mapping `env` and return a finite float."""
    tree = _parse_expr(expr)
    # Validate AST first so untrusted expressions fail immediately.
    _collect_and_validate(tree, [])
    num_env: dict[str, float] = {}
    for k, v in env.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            num_env[str(k)] = float(v)
    result = float(_eval_node(tree, num_env))
    if not math.isfinite(result):
        raise ValueError(f"Expression {expr!r} evaluated to non-finite result: {result}.")
    return result
