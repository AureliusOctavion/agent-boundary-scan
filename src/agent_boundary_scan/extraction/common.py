"""Shared AST-scanning and graph-building helpers for the Python-source extractors.

These are framework-agnostic building blocks used by every `.py` parser (langgraph, openai_agents,
crewai, fastmcp): resolving names, scanning a function body interprocedurally, adding IR nodes,
linking a tool list to DELEGATION edges, and following Command/Send control-flow handoffs. Keeping
them here means no parser imports internals from another parser — `langgraph` is a parser, not the
shared helper library it had grown into.

Names keep the leading underscore: they are package-internal to `extraction`, imported by the
sibling parser modules but not part of the public API.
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

# Upper bound on the transitive local-call closure scanned per node (pathological-input guard).
_MAX_INTERPROC_FUNCS = 100
_START_END = {"START": START_ID, "END": END_ID}


# --------------------------------------------------------------------------- ast utilities


def _dotted_name(expr: ast.expr) -> str | None:
    """Best-effort dotted name of a call target: Name -> "f", Attribute -> "a.b.c"."""
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        base = _dotted_name(expr.value)
        return f"{base}.{expr.attr}" if base else expr.attr
    return None


def _last_name(expr: ast.expr) -> str | None:
    """The final component of a dotted call target: `pkg.mod.ToolNode` -> "ToolNode"."""
    dotted = _dotted_name(expr)
    return dotted.split(".")[-1] if dotted else None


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
    """Resolve a node/tool expression to a name: a Name, an Attribute's attr, or a Call's callee.

    A Call covers inline tool instantiation like `TavilySearch()` -> "TavilySearch".
    """
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    if isinstance(expr, ast.Call):
        return _last_name(expr.func)
    return None


def _index_funcdefs(tree: ast.AST) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """Map function name -> its def. First definition wins on duplicate names."""
    out: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.setdefault(node.name, node)
    return out


def _unresolved(kind: str, call: ast.Call, p: Path) -> Unresolved:
    return Unresolved(kind=kind, detail=ast.unparse(call)[:120], file=str(p), line=call.lineno)


# --------------------------------------------------------------------------- body scanning


def _open_mode(call: ast.Call) -> str | None:
    """Resolve open()'s mode when it is a literal (2nd positional arg or mode= keyword)."""
    mode: object = None
    if len(call.args) >= 2 and isinstance(call.args[1], ast.Constant):
        mode = call.args[1].value
    for kw in call.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
            mode = kw.value.value
    return f"mode={mode}" if isinstance(mode, str) else None


def _scan_body(
    funcdef: ast.FunctionDef | ast.AsyncFunctionDef | None,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
) -> tuple[list[CallEvidence], bool, bool]:
    """Scan a function body for (calls, has_rejection, has_allowlist_check), interprocedurally.

    Follows bare-name calls into locally-defined functions (module-local call-graph expansion), so a
    dangerous operation factored into a helper the node calls is still attributed to the node. A
    visited set guards against recursion/mutual-recursion cycles, and the transitive closure is
    bounded by `_MAX_INTERPROC_FUNCS`. Only bare-name calls resolve — a dotted call (`obj.foo()`) is
    not followed, since the receiver's type cannot be resolved statically (documented limitation).

    A missing funcdef (unresolved/imported action) yields empty/False signals. `has_rejection` marks
    a raise/assert; `has_allowlist_check` marks an in/not-in membership comparison — either found in
    the node OR in a helper it calls (so a validator factored into a helper is still detected).
    """
    if funcdef is None:
        return [], False, False

    calls: list[CallEvidence] = []
    has_rejection = False
    has_allowlist_check = False
    visited: set[int] = set()
    worklist: list[ast.FunctionDef | ast.AsyncFunctionDef] = [funcdef]

    while worklist and len(visited) < _MAX_INTERPROC_FUNCS:
        current = worklist.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        for node in ast.walk(current):
            if isinstance(node, ast.Call):
                qualified = _dotted_name(node.func)
                if qualified is None:
                    continue
                detail = _open_mode(node) if qualified == "open" else None
                calls.append(
                    CallEvidence(qualified_name=qualified, line=node.lineno, detail=detail)
                )
                # Follow into a local function (bare-name calls only key into funcdefs).
                target = funcdefs.get(qualified)
                if target is not None and id(target) not in visited:
                    worklist.append(target)
            elif isinstance(node, (ast.Raise, ast.Assert)):
                has_rejection = True
            elif isinstance(node, ast.Compare) and any(
                isinstance(op, (ast.In, ast.NotIn)) for op in node.ops
            ):
                has_allowlist_check = True

    return calls, has_rejection, has_allowlist_check


# --------------------------------------------------------------------------- node / tool linking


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


def _ensure_tool_node(
    tool_name: str,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
    line: int,
) -> None:
    """Create a TOOL node once; a tool shared across agents is reused, not flagged as duplicate.

    Origin defaults to "langgraph" (the historical value); framework parsers that reuse this helper
    normalize the origin on their nodes afterward.
    """
    if tool_name in node_ids:
        return
    funcdef = funcdefs.get(tool_name)
    detected, has_rejection, has_allowlist = _scan_body(funcdef, funcdefs)
    node_ids.add(tool_name)
    result.nodes.append(
        Node(
            id=tool_name,
            kind=NodeKind.TOOL,
            name=tool_name,
            provenance=Provenance(origin="langgraph", file=str(p), line=line),
            detected_calls=detected,
            has_rejection=has_rejection,
            has_allowlist_check=has_allowlist,
        )
    )
    # A tool that returns Command(goto=...) is a handoff tool (the swarm pattern) — link the target.
    if funcdef is not None:
        _link_control_handoffs(funcdef, tool_name, result, p)


def _link_tools(
    owner_id: str,
    tools_expr: ast.expr | None,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
    line: int,
) -> None:
    """Create TOOL nodes + DELEGATION edges from owner_id for each tool in a tool-list expression.

    Accepts a list/tuple literal, or a ToolNode([...]) wrapper (unwrapped to its list). Non-literal
    tool lists (a variable, a comprehension) are surfaced as Unresolved rather than guessed.
    """
    if tools_expr is None:
        return  # e.g. a factory call with no tools argument -> model the agent node only.

    if isinstance(tools_expr, ast.Call) and _last_name(tools_expr.func) == "ToolNode":
        tools_expr = tools_expr.args[0] if tools_expr.args else None

    if not isinstance(tools_expr, (ast.List, ast.Tuple)):
        detail = ast.unparse(tools_expr)[:120] if tools_expr is not None else "<empty>"
        result.unresolved.append(
            Unresolved(kind="dynamic_tool_list", detail=detail, file=str(p), line=line)
        )
        return

    for element in tools_expr.elts:
        tool_name = _action_funcname(element)
        if tool_name is None:
            result.unresolved.append(
                Unresolved(
                    kind="dynamic_tool_ref",
                    detail=ast.unparse(element)[:120],
                    file=str(p),
                    line=line,
                )
            )
            continue
        _ensure_tool_node(tool_name, funcdefs, result, node_ids, p, line)
        result.edges.append(Edge(source=owner_id, target=tool_name, kind=EdgeKind.DELEGATION))


# --------------------------------------------------------------------------- control-flow handoffs


def _link_control_handoffs(
    funcdef: ast.FunctionDef | ast.AsyncFunctionDef,
    source_id: str,
    result: ExtractionResult,
    p: Path,
) -> None:
    """Link control-flow handoffs found in a node/tool body: Command(goto=...) and Send(...).

    Command(goto="agent") is dynamic agent-to-agent routing; Send("worker", ...) is fan-out
    dispatch. Both create a CALL edge from this node to the target node. Non-literal targets are
    surfaced as Unresolved rather than guessed. (Harmless on non-LangGraph bodies, which have no
    Command/Send calls.)
    """
    for node in ast.walk(funcdef):
        if not isinstance(node, ast.Call):
            continue
        name = _last_name(node.func)
        if name == "Command":
            _link_handoff_targets(
                _command_goto(node), node, source_id, result, p, "dynamic_command_goto"
            )
        elif name == "Send":
            _link_handoff_targets(
                [_send_target(node)], node, source_id, result, p, "dynamic_send_target"
            )


def _link_handoff_targets(
    targets: list[str | None],
    call: ast.Call,
    source_id: str,
    result: ExtractionResult,
    p: Path,
    unresolved_kind: str,
) -> None:
    for target in targets:
        if target is None:
            result.unresolved.append(_unresolved(unresolved_kind, call, p))
        else:
            result.edges.append(Edge(source=source_id, target=target, kind=EdgeKind.CALL))


def _command_goto(call: ast.Call) -> list[str | None]:
    """Resolve Command(goto=...) targets: a string literal, START/END, or a list of them."""
    goto = None
    for kw in call.keywords:
        if kw.arg == "goto":
            goto = kw.value
    if goto is None:
        return []  # Command(update=...) with no goto -> no edge
    if isinstance(goto, (ast.List, ast.Tuple)):
        return [_edge_endpoint(element) for element in goto.elts]
    return [_edge_endpoint(goto)]


def _send_target(call: ast.Call) -> str | None:
    """The destination node of Send(node, arg) — first positional arg, or `node=`."""
    if call.args:
        return _edge_endpoint(call.args[0])
    for kw in call.keywords:
        if kw.arg == "node":
            return _edge_endpoint(kw.value)
    return None
