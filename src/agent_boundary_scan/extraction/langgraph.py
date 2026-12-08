"""LangGraph source parser.

AST-walks Python source for statically-visible graph construction and emits IR nodes/edges plus
`Unresolved` entries for anything too dynamic to resolve. Framework-agnostic AST/scan/link helpers
live in `extraction.common`; this module holds only the LangGraph-specific construction handling.

Resolved patterns:
  - `g = StateGraph(...)` / `MessageGraph(...)`  -> track builder variable names
  - `g.add_node("name", fn)` / `g.add_node(fn)`  -> AGENT node (name from literal or fn name)
  - `g.add_edge("a", "b")` / `add_edge(START, "a")`    -> CALL edge (START/END -> sentinel ids)
  - `g.add_conditional_edges("a", router, {..: "b"})`  -> CALL edges to each literal path_map target

Tool wiring (an AGENT node linked to its TOOL nodes with DELEGATION edges):
  - `ToolNode([t1, t2])` registered as a node action
  - `create_react_agent(model, [t1, t2])` / `create_agent(model, tools=[...])`, as a node action,
    assigned to a variable then added, or standing alone as the whole app
  - `llm.bind_tools([t1, t2])` inside a node function body

Modern multi-agent control flow:
  - `Command(goto="agent")` / `Send("worker", ...)` -> CALL edge to the target (via common)
  - `compile(interrupt_before=[...], interrupt_after=[...])` -> marks those nodes as HITL boundaries

Human approval of a prebuilt agent's tools (D19, D22): `create_agent(middleware=[
HumanInTheLoopMiddleware(interrupt_on={"tool": True | {...}})])` and `create_react_agent(...,
interrupt_before=["tools"])`. Approval is per agent, so a tool counts as approved only if every
agent in the file that uses it approves it. An `interrupt_on` entry that is not a literal (decided
elsewhere) does not count and is reported (`conditional_approval`).

Node/tool bodies are scanned interprocedurally (local helpers included) — see common._scan_body.
"""

from __future__ import annotations

import ast
from pathlib import Path

from agent_boundary_scan.extraction.common import (
    ListIndex,
    PyModule,
    _action_funcname,
    _add_node,
    _as_module,
    _const_str,
    _definition,
    _edge_endpoint,
    _index_list_vars,
    _kwarg,
    _last_name,
    _link_control_handoffs,
    _link_tools,
    _scan_body,
    _unresolved,
    module_symbols,
)
from agent_boundary_scan.ir import (
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
    Unresolved,
)

_BUILDER_CTORS = frozenset({"StateGraph", "MessageGraph"})
# Prebuilt agent factories that bind a tool list to a model. `create_react_agent` (langgraph) is
# deprecated in favor of `create_agent` (langchain); both take tools as arg 2 / `tools=`.
_AGENT_FACTORIES = frozenset({"create_react_agent", "create_agent"})


def parse_langgraph_source(path: str | Path | PyModule) -> ExtractionResult:
    """Parse a LangGraph Python source file into an ExtractionResult.

    Raises ValueError if the file is not syntactically valid Python.
    """
    module = _as_module(path)  # a path, or a module already parsed by parse_python_source
    p, tree = module.path, module.tree

    funcdefs = module_symbols(module)
    lists = _index_list_vars(tree)
    builder_vars = _find_builder_vars(tree)
    factory_vars = _find_factory_vars(tree)  # var name -> the create_*agent Call it was assigned

    result = ExtractionResult()
    node_ids: set[str] = set()
    consumed_factory_vars: set[str] = set()
    interrupt_points: set[str] = set()
    agent_factories: dict[str, ast.Call] = {}  # agent node id -> the create_*agent call behind it

    for call in ast.walk(tree):
        if not _is_builder_call(call, builder_vars):
            continue
        method = call.func.attr  # type: ignore[union-attr]
        if method == "add_node":
            factory = _handle_add_node(
                call, funcdefs, lists, factory_vars, consumed_factory_vars, result, node_ids, p
            )
            if factory is not None:
                agent_factories.setdefault(_const_str(call.args[0]), factory)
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
        _handle_factory_agent(var, factory_call, funcdefs, lists, result, node_ids, p)
        agent_factories.setdefault(var, factory_call)

    # Nodes named in compile(interrupt_before/after=[...]) are human-in-the-loop pause points.
    for node in result.nodes:
        if node.id in interrupt_points:
            node.is_interrupt_point = True
    _apply_tool_approvals(agent_factories, result, p)

    return result


# --------------------------------------------------------------------------- discovery helpers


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
    lists: ListIndex,
    factory_vars: dict[str, ast.Call],
    consumed_factory_vars: set[str],
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
) -> ast.Call | None:
    """Add one graph node. Returns the create_*agent call when the node is a prebuilt agent."""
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
        return None

    # ToolNode([...]) registered directly as the action.
    if isinstance(action, ast.Call) and _last_name(action.func) == "ToolNode":
        _add_agent_node(result, node_ids, name, p, call.lineno)
        _link_tools(name, action, funcdefs, result, node_ids, p, call.lineno, lists)
        return None

    # create_react_agent(...)/create_agent(...) as the action.
    if isinstance(action, ast.Call) and _last_name(action.func) in _AGENT_FACTORIES:
        _add_agent_node(result, node_ids, name, p, call.lineno)
        _link_tools(
            name, _factory_tools_expr(action), funcdefs, result, node_ids, p, call.lineno, lists
        )
        return action

    # add_node("x", agent) where `agent = create_react_agent(...)` was assigned earlier.
    if isinstance(action, ast.Name) and action.id in factory_vars:
        consumed_factory_vars.add(action.id)
        _add_agent_node(result, node_ids, name, p, call.lineno)
        tools_expr = _factory_tools_expr(factory_vars[action.id])
        _link_tools(name, tools_expr, funcdefs, result, node_ids, p, call.lineno, lists)
        return factory_vars[action.id]

    # Plain function action: record its calls + boundary signals, and follow any bind_tools.
    fn_name = _action_funcname(action)
    funcdef = _definition(funcdefs, fn_name) if fn_name else None
    detected, has_rejection, has_allowlist = _scan_body(
        funcdef, funcdefs, gaps=result.unresolved, file=str(p)
    )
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
        _link_bound_tools(funcdef, name, funcdefs, lists, result, node_ids, p)
        _link_control_handoffs(funcdef, name, result, p)
    return None


def _handle_factory_agent(
    name: str,
    factory_call: ast.Call,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    lists: ListIndex,
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
) -> None:
    """Model a standalone `agent = create_react_agent(model, tools)` as AGENT node + TOOL nodes."""
    _add_agent_node(result, node_ids, name, p, factory_call.lineno)
    tools_expr = _factory_tools_expr(factory_call)
    _link_tools(name, tools_expr, funcdefs, result, node_ids, p, factory_call.lineno, lists)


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


# --------------------------------------------------------------------------- bind_tools wiring


def _link_bound_tools(
    funcdef: ast.FunctionDef | ast.AsyncFunctionDef,
    owner_id: str,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    lists: ListIndex,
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
        _link_tools(owner_id, tools_expr, funcdefs, result, node_ids, p, node.lineno, lists)


def _factory_tools_expr(call: ast.Call) -> ast.expr | None:
    """The tools argument of a create_react_agent/create_agent call (arg 2 or `tools=`)."""
    if len(call.args) >= 2:
        return call.args[1]
    for kw in call.keywords:
        if kw.arg == "tools":
            return kw.value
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


# --------------------------------------------------------------------------- edges


def _handle_add_edge(call: ast.Call, result: ExtractionResult, p: Path) -> None:
    if len(call.args) < 2:
        result.unresolved.append(_unresolved("malformed_add_edge", call, p))
        return
    first = call.args[0]
    # `add_edge(["a", "b"], "c")` is a join edge: c runs after a and b. Each start is an edge.
    starts = first.elts if isinstance(first, (ast.List, ast.Tuple)) else [first]
    sources = [name for s in starts for name in _endpoints(s)]
    targets = _endpoints(call.args[1])
    if not starts or None in sources or None in targets:
        result.unresolved.append(_unresolved("dynamic_edge", call, p))
    for source in sources:
        for target in targets:
            if source is not None and target is not None:
                result.edges.append(Edge(source=source, target=target, kind=EdgeKind.CALL))


def _endpoints(expr: ast.expr) -> list[str | None]:
    """Possible node names for an edge endpoint; `None` marks a part that cannot be resolved.

    `"a" if cond else "b"` can only be one of its branches, so both are edges (over-approximating
    reachability is the safe direction). A list is not a valid target, so it stays unresolved.
    """
    if isinstance(expr, ast.IfExp):
        return [*_endpoints(expr.body), *_endpoints(expr.orelse)]
    return [_edge_endpoint(expr)]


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


# --------------------------------------------------------------------------- tool approvals


def _apply_tool_approvals(
    agent_factories: dict[str, ast.Call], result: ExtractionResult, p: Path
) -> None:
    """D19/D22: a tool is a human-in-the-loop point if every agent in the file that uses it is a
    prebuilt agent that approves it (`interrupt_on`, or `interrupt_before=["tools"]`)."""
    approvals = {
        agent: _factory_approvals(call, result, p) for agent, call in agent_factories.items()
    }
    delegating: dict[str, set[str]] = {}
    for edge in result.edges:
        if edge.kind is EdgeKind.DELEGATION:
            delegating.setdefault(edge.target, set()).add(edge.source)
    for node in result.nodes:
        agents = delegating.get(node.id)
        if node.kind is NodeKind.TOOL and agents and all(
            agent in approvals and (_ALL in approvals[agent] or node.id in approvals[agent])
            for agent in agents
        ):
            node.is_interrupt_point = True


_ALL = "*"


def _factory_approvals(call: ast.Call, result: ExtractionResult, p: Path) -> set[str]:
    approved: set[str] = set()
    for key in ("interrupt_before", "interrupt_after"):
        value = _kwarg(call, key)
        names = value.elts if isinstance(value, (ast.List, ast.Tuple)) else [value]
        if value is not None and any(_const_str(n) in ("tools", _ALL) for n in names):
            approved.add(_ALL)
    middleware = _kwarg(call, "middleware")
    if not isinstance(middleware, (ast.List, ast.Tuple)):
        return approved
    for element in middleware.elts:
        if not (isinstance(element, ast.Call)
                and _last_name(element.func) == "HumanInTheLoopMiddleware"):
            continue
        table = _kwarg(element, "interrupt_on") or (element.args[0] if element.args else None)
        if not isinstance(table, ast.Dict) or None in table.keys:
            detail = "interrupt_on is not a literal"
            result.unresolved.append(_unresolved_detail("conditional_approval", element, p, detail))
            continue
        for key, setting in zip(table.keys, table.values, strict=True):
            tool_name = _const_str(key)
            verdict = _approval(setting)
            if tool_name is not None and verdict is True:
                approved.add(tool_name)
            elif verdict is None:
                result.unresolved.append(_unresolved_detail(
                    "conditional_approval", setting, p, f"{tool_name}: approval not a literal"
                ))
    return approved


def _approval(setting: ast.expr) -> bool | None:
    """True (always asks), False (never), None (not statically known)."""
    if isinstance(setting, ast.Constant) and isinstance(setting.value, bool):
        return setting.value
    if isinstance(setting, ast.Dict):
        return None if None in setting.keys else True  # `**spread` hides what it sets
    if isinstance(setting, ast.Call) and _last_name(setting.func) in ("InterruptOnConfig", "dict"):
        return None if any(k.arg is None for k in setting.keywords) else True
    return None


def _unresolved_detail(kind: str, node: ast.AST, p: Path, detail: str) -> Unresolved:
    return Unresolved(kind=kind, detail=detail, file=str(p), line=getattr(node, "lineno", None))
