"""LangGraph source parser.

AST-walks Python source for statically-visible graph construction and emits IR nodes/edges plus
`Unresolved` entries for anything too dynamic to resolve. For each node/tool function that
resolves to a local `def`, it records the raw list of calls the function makes (evidence for
Phase 3 classification) — it does not decide which calls are dangerous.

Resolved patterns (Phase 2 decision 2):
  - `g = StateGraph(...)` / `MessageGraph(...)`  -> track builder variable names
  - `g.add_node("name", fn)` / `g.add_node(fn)`  -> AGENT node (name from literal or fn name)
  - `g.add_node("tools", ToolNode([t1, t2]))`    -> AGENT node + TOOL children + DELEGATION edges
  - `g.add_edge("a", "b")` / `add_edge(START, "a")`    -> CALL edge (START/END -> sentinel ids)
  - `g.add_conditional_edges("a", router, {..: "b"})`  -> CALL edges to each literal path_map target

Known v1 limitations (documented, not silently handled):
  - No interprocedural analysis: calls made by helper functions a node calls are not followed.
  - Dynamic construction (variable node names, computed edges, non-literal path maps) is recorded
    as `Unresolved`, not analyzed.
  - Tools bound via `llm.bind_tools([...])` inside a node body are not structurally linked in v1;
    only `ToolNode` registration is resolved.
"""

from __future__ import annotations

import ast
from pathlib import Path

from agent_boundary_scan.ir import (
    END_ID,
    START_ID,
    CallEvidence,
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
    Unresolved,
)

_BUILDER_CTORS = frozenset({"StateGraph", "MessageGraph"})
_START_END = {"START": START_ID, "END": END_ID}


def parse_langgraph_source(path: str | Path) -> ExtractionResult:
    """Parse a LangGraph Python source file into an ExtractionResult.

    Raises ValueError if the file is not syntactically valid Python.
    """
    p = Path(path)
    src = p.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, filename=str(p))
    except SyntaxError as exc:
        raise ValueError(f"{p}: could not parse Python source: {exc}") from exc

    funcdefs = _index_funcdefs(tree)
    builder_vars = _find_builder_vars(tree)

    result = ExtractionResult()
    node_ids: set[str] = set()

    for call in ast.walk(tree):
        if not _is_builder_call(call, builder_vars):
            continue
        method = call.func.attr  # type: ignore[union-attr]
        if method == "add_node":
            _handle_add_node(call, funcdefs, result, node_ids, p)
        elif method == "add_edge":
            _handle_add_edge(call, result, p)
        elif method == "add_conditional_edges":
            _handle_conditional_edges(call, result, p)

    return result


# --------------------------------------------------------------------------- discovery helpers


def _index_funcdefs(tree: ast.AST) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """Map function name -> its def. First definition wins on duplicate names."""
    out: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.setdefault(node.name, node)
    return out


def _find_builder_vars(tree: ast.AST) -> set[str]:
    """Names bound to a StateGraph/MessageGraph instance, e.g. the `g` in `g = StateGraph(S)`."""
    out: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and _dotted_name(node.value.func) in _BUILDER_CTORS
        ):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out.add(target.id)
    return out


def _is_builder_call(node: ast.AST, builder_vars: set[str]) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in builder_vars
    )


# --------------------------------------------------------------------------- add_node


def _handle_add_node(
    call: ast.Call,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
) -> None:
    args = call.args
    if len(args) >= 2:
        # add_node(name, action): the name must be a string literal. A non-literal first arg is an
        # explicit-but-dynamic name and must NOT silently fall back to the action's function name.
        name = _const_str(args[0])
        action: ast.expr | None = args[1]
    elif len(args) == 1:
        # add_node(fn): the node name defaults to the function's name.
        action = args[0]
        name = action.id if isinstance(action, ast.Name) else None
    else:
        name, action = None, None

    if name is None:
        result.unresolved.append(_unresolved("dynamic_node_name", call, p))
        return

    # ToolNode([...]) registers tools; model the tools node and its wrapped tools explicitly.
    if isinstance(action, ast.Call) and _dotted_name(action.func) == "ToolNode":
        _handle_toolnode(name, call, action, funcdefs, result, node_ids, p)
        return

    detected: list[CallEvidence] = []
    fn_name = _action_funcname(action)
    if fn_name and fn_name in funcdefs:
        detected = _scan_calls(funcdefs[fn_name])

    _add_node(
        result,
        node_ids,
        Node(
            id=name,
            kind=NodeKind.AGENT,
            name=name,
            provenance=Provenance(origin="langgraph", file=str(p), line=call.lineno),
            detected_calls=detected,
        ),
    )


def _handle_toolnode(
    node_name: str,
    add_node_call: ast.Call,
    toolnode_call: ast.Call,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
) -> None:
    """Model `add_node("tools", ToolNode([t1, t2]))` as an AGENT node delegating to TOOL nodes."""
    _add_node(
        result,
        node_ids,
        Node(
            id=node_name,
            kind=NodeKind.AGENT,
            name=node_name,
            provenance=Provenance(origin="langgraph", file=str(p), line=add_node_call.lineno),
        ),
    )

    tools_list = toolnode_call.args[0] if toolnode_call.args else None
    if not isinstance(tools_list, (ast.List, ast.Tuple)):
        result.unresolved.append(_unresolved("dynamic_toolnode_tools", toolnode_call, p))
        return

    for element in tools_list.elts:
        tool_fn = _action_funcname(element)
        if tool_fn is None:
            result.unresolved.append(_unresolved("dynamic_tool_ref", toolnode_call, p))
            continue
        detected = _scan_calls(funcdefs[tool_fn]) if tool_fn in funcdefs else []
        _add_node(
            result,
            node_ids,
            Node(
                id=tool_fn,
                kind=NodeKind.TOOL,
                name=tool_fn,
                provenance=Provenance(origin="langgraph", file=str(p), line=toolnode_call.lineno),
                detected_calls=detected,
            ),
        )
        result.edges.append(Edge(source=node_name, target=tool_fn, kind=EdgeKind.DELEGATION))


# --------------------------------------------------------------------------- edges


def _handle_add_edge(call: ast.Call, result: ExtractionResult, p: Path) -> None:
    if len(call.args) < 2:
        result.unresolved.append(_unresolved("malformed_add_edge", call, p))
        return
    source = _edge_endpoint(call.args[0])
    target = _edge_endpoint(call.args[1])
    if source is None or target is None:
        result.unresolved.append(_unresolved("dynamic_edge", call, p))
        return
    result.edges.append(Edge(source=source, target=target, kind=EdgeKind.CALL))


def _handle_conditional_edges(call: ast.Call, result: ExtractionResult, p: Path) -> None:
    if not call.args:
        result.unresolved.append(_unresolved("malformed_conditional_edges", call, p))
        return
    source = _edge_endpoint(call.args[0])
    if source is None:
        result.unresolved.append(_unresolved("dynamic_conditional_source", call, p))
        return

    path_map = call.args[2] if len(call.args) >= 3 else None
    for kw in call.keywords:
        if kw.arg == "path_map":
            path_map = kw.value

    if not isinstance(path_map, ast.Dict):
        # Without a literal path map we cannot know the routing targets — flag, don't guess.
        result.unresolved.append(_unresolved("dynamic_conditional_edges", call, p))
        return

    for value in path_map.values:
        target = _edge_endpoint(value)
        if target is None:
            result.unresolved.append(_unresolved("dynamic_conditional_target", call, p))
            continue
        result.edges.append(Edge(source=source, target=target, kind=EdgeKind.CALL))


# --------------------------------------------------------------------------- call scanning


def _scan_calls(funcdef: ast.FunctionDef | ast.AsyncFunctionDef) -> list[CallEvidence]:
    """Record every resolvable call made in a function body (raw evidence, unfiltered)."""
    out: list[CallEvidence] = []
    for node in ast.walk(funcdef):
        if not isinstance(node, ast.Call):
            continue
        qualified = _dotted_name(node.func)
        if qualified is None:
            continue
        detail = _open_mode(node) if qualified == "open" else None
        out.append(CallEvidence(qualified_name=qualified, line=node.lineno, detail=detail))
    return out


def _open_mode(call: ast.Call) -> str | None:
    """Resolve open()'s mode when it is a literal (2nd positional arg or mode= keyword)."""
    mode: object = None
    if len(call.args) >= 2 and isinstance(call.args[1], ast.Constant):
        mode = call.args[1].value
    for kw in call.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
            mode = kw.value.value
    return f"mode={mode}" if isinstance(mode, str) else None


# --------------------------------------------------------------------------- ast utilities


def _dotted_name(expr: ast.expr) -> str | None:
    """Best-effort dotted name of a call target: Name -> "f", Attribute -> "a.b.c"."""
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        base = _dotted_name(expr.value)
        return f"{base}.{expr.attr}" if base else expr.attr
    return None


def _const_str(expr: ast.expr) -> str | None:
    return expr.value if isinstance(expr, ast.Constant) and isinstance(expr.value, str) else None


def _edge_endpoint(expr: ast.expr) -> str | None:
    """A string literal node name, or the START/END sentinels."""
    literal = _const_str(expr)
    if literal is not None:
        return literal
    if isinstance(expr, ast.Name) and expr.id in _START_END:
        return _START_END[expr.id]
    if isinstance(expr, ast.Attribute) and expr.attr in _START_END:
        return _START_END[expr.attr]
    return None


def _action_funcname(expr: ast.expr | None) -> str | None:
    """Resolve a node/tool action expression to a local function name, if it is one."""
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return None


def _add_node(result: ExtractionResult, node_ids: set[str], node: Node) -> None:
    """Add a node, keeping ids unique (first definition wins; duplicates surfaced)."""
    if node.id in node_ids:
        result.unresolved.append(
            Unresolved(
                kind="duplicate_node_name",
                detail=node.id,
                file=node.provenance.file,
                line=node.provenance.line,
            )
        )
        return
    node_ids.add(node.id)
    result.nodes.append(node)


def _unresolved(kind: str, call: ast.Call, p: Path) -> Unresolved:
    return Unresolved(kind=kind, detail=ast.unparse(call)[:120], file=str(p), line=call.lineno)
