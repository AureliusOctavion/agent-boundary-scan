"""AutoGen AgentChat parser (verified against autogen-agentchat / -core / -ext 0.7.5).

  - `a = AssistantAgent("a", model_client=..., tools=[f, FunctionTool(g, ...)], handoffs=[...])`
    -> an AGENT node with DELEGATION edges to each tool (function bodies scanned). `handoffs` name
    other agents (a string, `Handoff(target=...)`, or the agent itself): CALL edges.
  - `CodeExecutorAgent("c", code_executor=X(...), approval_func=f)` -> a TOOL node for the executor
    (`c.X`), classified by its class as CODE_EXEC, sandboxed or not (D11). An approval function is
    a human-in-the-loop boundary on that executor (D10).
  - Teams (`RoundRobinGroupChat`, `SelectorGroupChat`, `Swarm`, `MagenticOneGroupChat`): every
    participant sees the shared conversation, so each pair of participants gets DATA_FLOW edges
    both ways (shared context, not delegation; handoffs are the delegation).
    `DiGraphBuilder().add_edge(a, b)` (GraphFlow) gives a CALL edge a -> b.
  - `workbench=` (e.g. an MCP workbench) cannot be seen statically and is reported.

Only runs on modules importing `autogen_agentchat`, `autogen_core` or `autogen_ext`.
"""

from __future__ import annotations

import ast
from pathlib import Path

from agent_boundary_scan.extraction.common import (
    PyModule,
    _add_node,
    _as_module,
    _const_str,
    _find_constructor_vars,
    _imports_any,
    _index_list_vars,
    _kwarg,
    _last_name,
    _link_tools,
    _unwrap_tools,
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

_ORIGIN = "autogen"
_PACKAGES = frozenset({"autogen_agentchat", "autogen_core", "autogen_ext"})
_AGENTS = frozenset({"AssistantAgent", "CodeExecutorAgent", "UserProxyAgent"})
_TEAMS = frozenset({"RoundRobinGroupChat", "SelectorGroupChat", "Swarm", "MagenticOneGroupChat"})
_TOOL_WRAPPERS = frozenset({"FunctionTool"})


def parse_autogen_source(path: str | Path | PyModule) -> ExtractionResult:
    """Parse an AutoGen AgentChat file. Empty if it isn't one."""
    module = _as_module(path)
    p, tree = module.path, module.tree
    if not imports_autogen(tree):
        return ExtractionResult()
    agent_vars = _find_constructor_vars(tree, _AGENTS)
    if not agent_vars:
        return ExtractionResult()

    funcdefs = module_symbols(module)
    lists = _index_list_vars(tree)
    wrapped = _find_constructor_vars(tree, _TOOL_WRAPPERS)
    result = ExtractionResult()
    node_ids: set[str] = set()
    by_name: dict[str, str] = {}
    gated: set[str] = set()

    for var, call in agent_vars.items():
        name = _agent_name(call) or var
        by_name.setdefault(name, var)
        _add_node(result, node_ids, Node(
            id=var, kind=NodeKind.AGENT, name=name,
            provenance=Provenance(origin=_ORIGIN, file=str(p), line=call.lineno),
        ))

    for var, call in agent_vars.items():
        tools, _, dynamic = _unwrap_tools(_kwarg(call, "tools"), lists, _TOOL_WRAPPERS,
                                         bound=wrapped)
        _report(result, dynamic, "dynamic_tool_list", p, call.lineno)
        _link_tools(var, tools, funcdefs, result, node_ids, p, call.lineno, lists)

        executor = _executor_class(_kwarg(call, "code_executor"), lists)
        if executor is not None:
            exec_id = f"{var}.{executor}"
            _add_node(result, node_ids, Node(
                id=exec_id, kind=NodeKind.TOOL, name=executor,
                description="code executor (runs model-written code)",
                provenance=Provenance(origin=_ORIGIN, file=str(p), line=call.lineno),
            ))
            result.edges.append(Edge(source=var, target=exec_id, kind=EdgeKind.DELEGATION))
            approval = _kwarg(call, "approval_func")
            if approval is not None and not (isinstance(approval, ast.Constant)
                                             and approval.value is None):
                gated.add(exec_id)

        for target in _handoff_targets(_kwarg(call, "handoffs"), agent_vars, by_name, result, p,
                                       call.lineno):
            result.edges.append(Edge(source=var, target=target, kind=EdgeKind.CALL))

        workbench = _kwarg(call, "workbench")
        if workbench is not None and not (isinstance(workbench, ast.Constant)
                                          and workbench.value is None):
            _report(result, [ast.unparse(workbench)[:120]], "external_toolset", p, call.lineno)

    # A team is one shared conversation: what any member says reaches every other member. That is
    # data flow, not delegation (no member hands control to another), so cycles through it are not
    # delegation cycles. A handoff between the same pair stays a CALL edge.
    delegations = {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.CALL}
    for members in _team_members(tree, agent_vars):
        for a in members:
            for b in members:
                if a != b and (a, b) not in delegations:
                    result.edges.append(Edge(source=a, target=b, kind=EdgeKind.DATA_FLOW))
    for a, b in _graph_flow_edges(tree, agent_vars):
        result.edges.append(Edge(source=a, target=b, kind=EdgeKind.CALL))

    for node in result.nodes:
        node.provenance.origin = _ORIGIN
        if node.id in gated:
            node.is_interrupt_point = True  # approval_func: a human approves each execution (D10)
    return result


def imports_autogen(tree: ast.AST) -> bool:
    return _imports_any(tree, _PACKAGES)


def _agent_name(call: ast.Call) -> str | None:
    if call.args:
        return _const_str(call.args[0])
    name = _kwarg(call, "name")
    return _const_str(name) if name is not None else None


def _executor_class(expr: ast.expr | None, lists) -> str | None:
    if isinstance(expr, ast.Call):
        return _last_name(expr.func)
    if isinstance(expr, ast.Name) and lists is not None:
        return lists.instances.get(expr.id)
    return None


def _handoff_targets(expr, agent_vars, by_name, result, p, line) -> list[str]:
    if expr is None:
        return []
    if not isinstance(expr, (ast.List, ast.Tuple)):
        _report(result, [ast.unparse(expr)[:120]], "dynamic_handoffs", p, line)
        return []
    out = []
    for element in expr.elts:
        target = None
        if isinstance(element, ast.Name) and element.id in agent_vars:
            target = element.id
        else:
            name = _const_str(element)
            if name is None and isinstance(element, ast.Call) and _last_name(element.func) == \
                    "Handoff":
                arg = _kwarg(element, "target") or (element.args[0] if element.args else None)
                name = _const_str(arg) if arg is not None else None
            target = by_name.get(name) if name else None
        if target is None:
            _report(result, [ast.unparse(element)[:120]], "dynamic_handoff", p, line)
        else:
            out.append(target)
    return out


def _team_members(tree, agent_vars) -> list[list[str]]:
    groups = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _last_name(node.func) in _TEAMS):
            continue
        participants = node.args[0] if node.args else _kwarg(node, "participants")
        if isinstance(participants, (ast.List, ast.Tuple)):
            members = [e.id for e in participants.elts
                       if isinstance(e, ast.Name) and e.id in agent_vars]
            if len(members) > 1:
                groups.append(members)
    return groups


def _graph_flow_edges(tree, agent_vars) -> list[tuple[str, str]]:
    builders = set(_find_constructor_vars(tree, {"DiGraphBuilder"}))
    out = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_edge"
            and _chain_root(node.func.value) in builders
            and len(node.args) >= 2
            and all(isinstance(a, ast.Name) and a.id in agent_vars for a in node.args[:2])
        ):
            out.append((node.args[0].id, node.args[1].id))
    return out


def _chain_root(expr: ast.expr) -> str | None:
    """`builder.add_node(a).add_edge(...)`: the variable at the start of a method chain."""
    while isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        expr = expr.func.value
    return expr.id if isinstance(expr, ast.Name) else None


def _report(result, details, kind: str, p: Path, line: int) -> None:
    for detail in details:
        result.unresolved.append(Unresolved(kind=kind, detail=detail, file=str(p), line=line))
