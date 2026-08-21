"""LangGraph source parser.

AST-walks Python source for statically-visible graph construction and emits IR nodes/edges plus
`Unresolved` entries for anything too dynamic to resolve. For each node/tool function that
resolves to a local `def`, it records the raw list of calls the function makes (evidence for
Phase 3 classification) — it does not decide which calls are dangerous.

Resolved patterns:
  - `g = StateGraph(...)` / `MessageGraph(...)`  -> track builder variable names
  - `g.add_node("name", fn)` / `g.add_node(fn)`  -> AGENT node (name from literal or fn name)
  - `g.add_edge("a", "b")` / `add_edge(START, "a")`    -> CALL edge (START/END -> sentinel ids)
  - `g.add_conditional_edges("a", router, {..: "b"})`  -> CALL edges to each literal path_map target

Tool wiring (the ways a LangGraph agent gains tool/sink reach) — all four link an AGENT node to
its TOOL nodes with DELEGATION edges:
  - `ToolNode([t1, t2])` registered as a node action
  - `create_react_agent(model, [t1, t2])` / `create_agent(model, tools=[...])`, whether used as a
    node action, assigned to a variable then added, or standing alone as the whole app
  - `llm.bind_tools([t1, t2])` inside a node function body

Modern multi-agent control flow (resolved from node/tool bodies and the compile call):
  - `Command(goto="agent")` / `Send("worker", ...)` -> CALL edge to the target (dynamic handoff /
    fan-out, incl. handoff tools that return Command)
  - `compile(interrupt_before=[...], interrupt_after=[...])` -> marks those nodes as human-in-the-
    loop trust boundaries

Interprocedural: a node's body is scanned together with the local helper functions it calls
(module-local, bare-name resolution, cycle-guarded — see `_scan_body`), so a dangerous op factored
into a helper is still attributed to the node.

Known limitations (documented, not silently handled):
  - Interprocedural resolution is bare-name and module-local only: calls into imported/third-party
    code and method calls (`obj.foo()`, receiver type unknown) are not followed.
  - Dynamic construction (variable node names, computed edges, non-literal tool/path lists) is
    recorded as `Unresolved`, not analyzed.
  - `bind_tools` is only followed inside a node's own body, not when an llm is bound at module
    scope and shared across nodes.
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

_BUILDER_CTORS = frozenset({"StateGraph", "MessageGraph"})
# Prebuilt agent factories that bind a tool list to a model. `create_react_agent` (langgraph) is
# deprecated in favor of `create_agent` (langchain); both take tools as arg 2 / `tools=`.
_AGENT_FACTORIES = frozenset({"create_react_agent", "create_agent"})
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
    factory_vars = _find_factory_vars(tree)  # var name -> the create_*agent Call it was assigned

    result = ExtractionResult()
    node_ids: set[str] = set()
    consumed_factory_vars: set[str] = set()
    interrupt_points: set[str] = set()

    for call in ast.walk(tree):
        if not _is_builder_call(call, builder_vars):
            continue
        method = call.func.attr  # type: ignore[union-attr]
        if method == "add_node":
            _handle_add_node(
                call, funcdefs, factory_vars, consumed_factory_vars, result, node_ids, p
            )
        elif method == "add_edge":
            _handle_add_edge(call, result, p)
        elif method == "add_conditional_edges":
            _handle_conditional_edges(call, result, p)
        elif method == "compile":
            interrupt_points |= _compile_interrupt_nodes(call)

    # Standalone `agent = create_react_agent(model, tools)` used as the app itself, never wired into
    # a StateGraph node. Skip any factory var already consumed by an add_node above.
    for var, factory_call in factory_vars.items():
        if var in consumed_factory_vars or var in node_ids:
            continue
        _handle_factory_agent(var, factory_call, funcdefs, result, node_ids, p)

    # Nodes named in compile(interrupt_before/after=[...]) are human-in-the-loop pause points.
    for node in result.nodes:
        if node.id in interrupt_points:
            node.is_interrupt_point = True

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
            and _last_name(node.value.func) in _BUILDER_CTORS
        ):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out.add(target.id)
    return out


def _find_factory_vars(tree: ast.AST) -> dict[str, ast.Call]:
    """Names bound to a create_react_agent/create_agent call (e.g. `agent = create_agent(...)`)."""
    out: dict[str, ast.Call] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and _last_name(node.value.func) in _AGENT_FACTORIES
        ):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out.setdefault(target.id, node.value)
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
    factory_vars: dict[str, ast.Call],
    consumed_factory_vars: set[str],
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

    # ToolNode([...]) registered directly as the action.
    if isinstance(action, ast.Call) and _last_name(action.func) == "ToolNode":
        _add_agent_node(result, node_ids, name, p, call.lineno)
        _link_tools(name, action, funcdefs, result, node_ids, p, call.lineno)
        return

    # create_react_agent(...)/create_agent(...) as the action.
    if isinstance(action, ast.Call) and _last_name(action.func) in _AGENT_FACTORIES:
        _add_agent_node(result, node_ids, name, p, call.lineno)
        _link_tools(name, _factory_tools_expr(action), funcdefs, result, node_ids, p, call.lineno)
        return

    # add_node("x", agent) where `agent = create_react_agent(...)` was assigned earlier.
    if isinstance(action, ast.Name) and action.id in factory_vars:
        consumed_factory_vars.add(action.id)
        _add_agent_node(result, node_ids, name, p, call.lineno)
        tools_expr = _factory_tools_expr(factory_vars[action.id])
        _link_tools(name, tools_expr, funcdefs, result, node_ids, p, call.lineno)
        return

    # Plain function action: record its calls + boundary signals, and follow any bind_tools.
    fn_name = _action_funcname(action)
    funcdef = funcdefs.get(fn_name) if fn_name else None
    detected, has_rejection, has_allowlist = _scan_body(funcdef, funcdefs)
    _add_node(
        result,
        node_ids,
        Node(
            id=name,
            kind=NodeKind.AGENT,
            name=name,
            provenance=Provenance(origin="langgraph", file=str(p), line=call.lineno),
            detected_calls=detected,
            has_rejection=has_rejection,
            has_allowlist_check=has_allowlist,
        ),
    )
    if funcdef is not None:
        _link_bound_tools(funcdef, name, funcdefs, result, node_ids, p)
        _link_control_handoffs(funcdef, name, result, p)


def _handle_factory_agent(
    name: str,
    factory_call: ast.Call,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
) -> None:
    """Model a standalone `agent = create_react_agent(model, tools)` as AGENT node + TOOL nodes."""
    _add_agent_node(result, node_ids, name, p, factory_call.lineno)
    tools_expr = _factory_tools_expr(factory_call)
    _link_tools(name, tools_expr, funcdefs, result, node_ids, p, factory_call.lineno)


# --------------------------------------------------------------------------- tool linking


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


def _link_bound_tools(
    funcdef: ast.FunctionDef | ast.AsyncFunctionDef,
    owner_id: str,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
) -> None:
    """Follow `something.bind_tools([...])` calls inside a node body and link the tools."""
    for node in ast.walk(funcdef):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr != "bind_tools":
            continue
        tools_expr = node.args[0] if node.args else None
        if tools_expr is None:
            for kw in node.keywords:
                if kw.arg == "tools":
                    tools_expr = kw.value
        _link_tools(owner_id, tools_expr, funcdefs, result, node_ids, p, node.lineno)


def _link_control_handoffs(
    funcdef: ast.FunctionDef | ast.AsyncFunctionDef,
    source_id: str,
    result: ExtractionResult,
    p: Path,
) -> None:
    """Link modern control-flow handoffs found in a node/tool body: Command(goto=...) and Send(...).

    Command(goto="agent") is dynamic agent-to-agent routing; Send("worker", ...) is fan-out
    dispatch. Both create a CALL edge from this node to the target node. Non-literal targets are
    surfaced as Unresolved rather than guessed.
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


def _compile_interrupt_nodes(call: ast.Call) -> set[str]:
    """Literal node names from compile(interrupt_before=[...], interrupt_after=[...])."""
    names: set[str] = set()
    for kw in call.keywords:
        if kw.arg in ("interrupt_before", "interrupt_after") and isinstance(
            kw.value, (ast.List, ast.Tuple)
        ):
            for element in kw.value.elts:
                literal = _const_str(element)
                if literal is not None:
                    names.add(literal)
    return names


def _factory_tools_expr(call: ast.Call) -> ast.expr | None:
    """The tools argument of a create_react_agent/create_agent call (arg 2 or `tools=`)."""
    if len(call.args) >= 2:
        return call.args[1]
    for kw in call.keywords:
        if kw.arg == "tools":
            return kw.value
    return None


def _ensure_tool_node(
    tool_name: str,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
    line: int,
) -> None:
    """Create a TOOL node once; a tool shared across agents is reused, not flagged as duplicate."""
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


def _add_agent_node(
    result: ExtractionResult, node_ids: set[str], name: str, p: Path, line: int
) -> None:
    _add_node(
        result,
        node_ids,
        Node(
            id=name,
            kind=NodeKind.AGENT,
            name=name,
            provenance=Provenance(origin="langgraph", file=str(p), line=line),
        ),
    )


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
