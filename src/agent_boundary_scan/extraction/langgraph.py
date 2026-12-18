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

Graphs and gaps (roadmap Phase 6a):
  - D33: each builder is its own graph. Nodes and edges added through it carry `graph =
    "<file>:<line>"`, the latest assignment of its variable before the call in the innermost scope
    that assigns it; a builder that is a function parameter has no key and stays with its file
    (`pipeline._graph_units` joins a file's graphs whenever an edge crosses them). Interrupts and
    approvals are per builder.
  - D32: an action is read through `partial` / `RunnableCallable` / `RunnableLambda`, a `ToolNode`
    variable and a lambda (scanned as a function); anything else with no readable body (a compiled
    subgraph, `agents["x"].run`) is reported as `unresolved_node_action`, never left silent.

Node/tool bodies are scanned interprocedurally (local helpers included) — see common._scan_body.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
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
    _find_constructor_vars,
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
    builder_keys = _builder_keys(tree, p)
    factory_vars = _find_factory_vars(tree)  # var name -> the create_*agent Call it was assigned
    locals_ = _LocalValues(
        factories=factory_vars,
        tool_nodes=_find_constructor_vars(tree, {"ToolNode"}),
        subgraphs=_find_compiled_vars(tree),
    )

    result = ExtractionResult()
    # D33: node ids are unique per builder, and everything a builder call adds is tagged with that
    # builder's key, so two graphs built in one file are analyzed apart. None: builder not traced.
    ids_by_graph: dict[str | None, set[str]] = defaultdict(set)
    consumed_factory_vars: set[str] = set()
    interrupt_points: dict[str | None, set[str]] = defaultdict(set)
    agent_factories: dict[tuple[str | None, str], ast.Call] = {}  # (graph, agent id) -> its call

    for call in ast.walk(tree):
        if not _is_builder_call(call, builder_vars):
            continue
        key = builder_keys.get(id(call))
        first_node, first_edge = len(result.nodes), len(result.edges)
        method = call.func.attr  # type: ignore[union-attr]
        if method == "add_node":
            factory = _handle_add_node(
                call, funcdefs, lists, locals_, consumed_factory_vars, result, ids_by_graph[key], p
            )
            if factory is not None:
                agent_factories.setdefault((key, _const_str(call.args[0])), factory)
        elif method == "add_edge":
            _handle_add_edge(call, result, p)
        elif method == "add_conditional_edges":
            _handle_conditional_edges(call, result, p)
        elif method == "compile":
            interrupt_points[key] |= _compile_interrupt_nodes(call)
        for node in result.nodes[first_node:]:
            node.graph = key
        for edge in result.edges[first_edge:]:
            edge.graph = key

    # Standalone `agent = create_react_agent(model, tools)` used as the app itself, never wired into
    # a StateGraph node. Skip any factory var already consumed by an add_node above.
    for var, factory_call in factory_vars.items():
        if var in consumed_factory_vars or any(var in ids for ids in ids_by_graph.values()):
            continue
        _handle_factory_agent(var, factory_call, funcdefs, lists, result, ids_by_graph[None], p)
        agent_factories.setdefault((None, var), factory_call)

    # Nodes named in compile(interrupt_before/after=[...]) are human-in-the-loop pause points, in
    # the graph that builder compiles.
    for node in result.nodes:
        if node.id in interrupt_points.get(node.graph, ()):
            node.is_interrupt_point = True
    _apply_tool_approvals(agent_factories, result, p)

    return result


# --------------------------------------------------------------------------- discovery helpers


@dataclass
class _LocalValues:
    """Variables of the file a node action can name: `x = create_agent(...)`, `x = ToolNode([...])`
    and `x = builder.compile()` (a compiled subgraph)."""

    factories: dict[str, ast.Call]
    tool_nodes: dict[str, ast.Call]
    subgraphs: set[str]


def _builder_assignments(tree: ast.AST) -> list[tuple[ast.AST, str]]:
    """(assignment, variable) for each `g = StateGraph(...)` / `g: T = StateGraph(...)`."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if isinstance(value, ast.Call) and _last_name(value.func) in _BUILDER_CTORS:
            out.extend((node, t.id) for t in targets if isinstance(t, ast.Name))
    return out


def _find_builder_vars(tree: ast.AST) -> set[str]:
    """Names bound to a StateGraph/MessageGraph instance, e.g. the `g` in `g = StateGraph(S)`."""
    return {var for _, var in _builder_assignments(tree)}


_SCOPES = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _builder_keys(tree: ast.AST, p: Path) -> dict[int, str]:
    """D33: id(call) -> "<file>:<line>" of the builder each `g.method(...)` call is made on.

    The builder is the latest `g = StateGraph(...)` at or before the call in the innermost scope
    that assigns `g` (closures included). A call whose `g` is a parameter of an enclosing function
    (a builder passed in), or that no assignment reaches, gets no key and stays in the file's graph.
    """
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def scope_of(node: ast.AST) -> ast.AST | None:
        node = parents.get(node)
        while node is not None and not isinstance(node, _SCOPES):
            node = parents.get(node)
        return node

    sites: dict[tuple[int, str], list[int]] = defaultdict(list)  # (id(scope), var) -> lines
    for assignment, var in _builder_assignments(tree):
        sites[(id(scope_of(assignment)), var)].append(assignment.lineno)

    keys: dict[int, str] = {}
    for call in ast.walk(tree):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)):
            continue
        var = call.func.value.id
        scope = scope_of(call)
        while scope is not None:
            if var in _parameters(scope):
                break
            lines = sites.get((id(scope), var))
            if lines:
                before = [line for line in lines if line <= call.lineno]
                if before:
                    keys[id(call)] = f"{p}:{max(before)}"
                break
            scope = scope_of(scope)
    return keys


def _parameters(scope: ast.AST) -> set[str]:
    if isinstance(scope, ast.Module):
        return set()
    a = scope.args  # type: ignore[attr-defined]
    names = [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]
    return {n.arg for n in names if n is not None}


def _find_compiled_vars(tree: ast.AST) -> set[str]:
    """Names bound to `<something>.compile(...)`: compiled graphs, used as subgraph nodes."""
    out: set[str] = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and _is_compile_call(node.value)):
            out |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return out


def _is_compile_call(expr: ast.expr | None) -> bool:
    return (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
            and expr.func.attr == "compile")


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
    locals_: _LocalValues,
    consumed_factory_vars: set[str],
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
) -> ast.Call | None:
    """Add one graph node. Returns the create_*agent call when the node is a prebuilt agent.

    A node whose action cannot be resolved to a body still becomes a node (edges name it), but is
    reported as `unresolved_node_action` (D32): an empty node would otherwise hide every path
    through it.
    """
    factory_vars = locals_.factories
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
    action = _unwrap_action(action)

    # A ToolNode variable (`tool_node = ToolNode([...])`) is read as the ToolNode call it holds.
    if (isinstance(action, ast.Name) and action.id in locals_.tool_nodes
            and _definition(funcdefs, action.id) is None):
        action = locals_.tool_nodes[action.id]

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
    if isinstance(action, ast.Lambda):  # `add_node("x", lambda state: ...)`: its body is right here
        funcdef = _lambda_def(action, name)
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
    else:
        subgraph = _is_compile_call(action) or (
            isinstance(action, ast.Name) and action.id in locals_.subgraphs
        )
        what = "compiled subgraph " if subgraph else ""
        result.unresolved.append(Unresolved(
            kind="unresolved_node_action",
            detail=f"{name}: {what}{ast.unparse(action)[:80] if action is not None else '?'}",
            file=str(p),
            line=call.lineno,
        ))
    return None


def _lambda_def(action: ast.Lambda, name: str) -> ast.FunctionDef:
    """A lambda as the function `def <name>(<args>): return <body>`, so it is scanned like one."""
    body = ast.Return(value=action.body, lineno=action.lineno, col_offset=action.col_offset)
    funcdef = ast.FunctionDef(name=name, args=action.args, body=[body], decorator_list=[],
                              returns=None)
    funcdef.lineno, funcdef.col_offset = action.lineno, action.col_offset
    return funcdef


# Wrappers whose first argument is the function that runs as the node (D32).
_ACTION_WRAPPERS = frozenset({"partial", "RunnableCallable", "RunnableLambda"})


def _unwrap_action(action: ast.expr | None) -> ast.expr | None:
    """`partial(fn, ...)` / `RunnableCallable(fn, afn)` / `RunnableLambda(fn)` -> `fn` (the first
    argument that is not None: `RunnableCallable(None, afn)` runs `afn`)."""
    while isinstance(action, ast.Call) and _last_name(action.func) in _ACTION_WRAPPERS:
        candidates = [
            a for a in [*action.args, *(k.value for k in action.keywords if k.arg == "func")]
            if not (isinstance(a, ast.Constant) and a.value is None)
        ]
        if not candidates:
            return action
        action = candidates[0]
    return action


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
    agent_factories: dict[tuple[str | None, str], ast.Call], result: ExtractionResult, p: Path
) -> None:
    """D19/D22: a tool is a human-in-the-loop point if every agent in its graph that uses it is a
    prebuilt agent that approves it (`interrupt_on`, or `interrupt_before=["tools"]`). Agents and
    tools are keyed by (graph, id): one file may build several graphs (D33)."""
    approvals = {
        agent: _factory_approvals(call, result, p) for agent, call in agent_factories.items()
    }
    delegating: dict[tuple[str | None, str], set[tuple[str | None, str]]] = {}
    for edge in result.edges:
        if edge.kind is EdgeKind.DELEGATION:
            delegating.setdefault((edge.graph, edge.target), set()).add((edge.graph, edge.source))
    for node in result.nodes:
        agents = delegating.get((node.graph, node.id))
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
