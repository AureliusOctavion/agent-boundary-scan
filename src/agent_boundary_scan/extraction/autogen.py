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
    `DiGraphBuilder().add_edge(a, b)` (GraphFlow) gives a CALL edge a -> b (an agent, or a
    local agent's name). A participant list held in a variable is followed; what cannot be read
    is reported (`dynamic_participant(s)`, `dynamic_graph_edge`), never dropped.
  - Imported agents (D35): a participant or GraphFlow endpoint that is an imported name
    (`worker`, `w` for `import ... as w`, `mod.worker`) is recorded as an AgentRef and gets the
    edges a local one would, under the name as written; the pipeline pulls the defining file's
    agent in. A file that only assembles imported agents into a team is parsed too. With a
    `from m import *`, a bare name the module never binds counts as imported.
    `ExtractionResult.agents` maps each module-level agent variable to the node ids it may hold
    (see `common.AgentVars`); a variable bound to an agent more than once keeps every agent
    (later ones as `var@line`), references by name reaching the first.
  - A `FunctionTool(fn)` bound in another scanned file and imported into `tools=[...]` is linked
    as a local one (`common._link_imported_wrappers`); one that cannot be followed is an
    `unresolved_tool` gap.
  - `workbench=` (e.g. an MCP workbench) cannot be seen statically and is reported.

Only runs on modules importing `autogen_agentchat`, `autogen_core` or `autogen_ext`.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

from agent_boundary_scan.extraction.common import (
    ImportTables,
    ListIndex,
    PyModule,
    _add_node,
    _agent_target,
    _as_module,
    _const_str,
    _find_agent_bindings,
    _find_constructor_vars,
    _flatten_tool_exprs,
    _import_tables,
    _imports_any,
    _index_list_vars,
    _kwarg,
    _last_name,
    _link_imported_wrappers,
    _link_tools,
    _local_agent_id,
    _unwrap_tools,
    framework_names,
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
    found = _find_agent_bindings(tree, _AGENTS)
    agent_vars = found.first
    if not agent_vars and not _assembles_agents(tree):
        return ExtractionResult()  # a team of imported agents still has edges (D35)

    funcdefs = module_symbols(module)
    lists = _index_list_vars(tree)
    imports = _import_tables(tree)
    wrappers = framework_names(_TOOL_WRAPPERS, imports)  # `FunctionTool as FT` included
    wrapped = _find_constructor_vars(tree, wrappers)
    result = ExtractionResult(agents=found.module)
    node_ids: set[str] = set()
    by_name: dict[str, str] = {}
    gated: set[str] = set()

    for agent_id, var, call in found.bindings:
        name = _agent_name(call) or var
        by_name.setdefault(name, agent_id)
        _add_node(result, node_ids, Node(
            id=agent_id, kind=NodeKind.AGENT, name=name,
            provenance=Provenance(origin=_ORIGIN, file=str(p), line=call.lineno),
        ))

    for var, _, call in found.bindings:  # `var` is the agent's node id from here on
        tools, _, dynamic = _unwrap_tools(_kwarg(call, "tools"), lists, wrappers,
                                         bound=wrapped)
        _report(result, dynamic, "dynamic_tool_list", p, call.lineno)
        tools, _, _ = _link_imported_wrappers(var, tools, module, wrappers, None, result,
                                              node_ids, p, call.lineno)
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
                                       call.lineno, framework_names({"Handoff"}, imports)):
            result.edges.append(Edge(source=var, target=target, kind=EdgeKind.CALL))

        workbench = _kwarg(call, "workbench")
        if workbench is not None and not (isinstance(workbench, ast.Constant)
                                          and workbench.value is None):
            _report(result, [ast.unparse(workbench)[:120]], "external_toolset", p, call.lineno)

    # A team is one shared conversation: what any member says reaches every other member. That is
    # data flow, not delegation (no member hands control to another), so cycles through it are not
    # delegation cycles. A handoff between the same pair stays a CALL edge.
    delegations = {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.CALL}
    refs = _Refs(agent_vars, by_name, imports, lists, result, p)
    for members in _team_members(tree, refs):
        for a in members:
            for b in members:
                if a != b and (a, b) not in delegations:
                    result.edges.append(Edge(source=a, target=b, kind=EdgeKind.DATA_FLOW))
    for a, b in _graph_flow_edges(tree, refs):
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
        return lists.instance_at(expr.id, expr)
    return None


def _handoff_targets(expr, agent_vars, by_name, result, p, line, handoff) -> list[str]:
    if expr is None:
        return []
    if not isinstance(expr, (ast.List, ast.Tuple)):
        _report(result, [ast.unparse(expr)[:120]], "dynamic_handoffs", p, line)
        return []
    out = []
    for element in expr.elts:
        target = _local_agent_id(element, agent_vars)  # a rebound import: `var@line`
        if target is None:
            name = _const_str(element)
            if name is None and isinstance(element, ast.Call) and handoff.match(element.func):
                arg = _kwarg(element, "target") or (element.args[0] if element.args else None)
                name = _const_str(arg) if arg is not None else None
            target = by_name.get(name) if name else None
        if target is None:
            _report(result, [ast.unparse(element)[:120]], "dynamic_handoff", p, line)
        else:
            out.append(target)
    return out


@dataclass(frozen=True)
class _Refs:
    """What a participant can name in this file: a local agent variable, an imported name (D35,
    recorded as an AgentRef), or (in a GraphFlow edge) a local agent's `name` string."""

    agent_vars: dict[str, ast.Call]
    by_name: dict[str, str]
    imports: ImportTables
    lists: ListIndex
    result: ExtractionResult
    p: Path

    def target(self, expr: ast.expr, names: bool = False) -> str | None:
        literal = _const_str(expr)
        if names and literal is not None:
            return self.by_name.get(literal)
        return _agent_target(expr, self.agent_vars, self.imports, self.result)

    def report(self, kind: str, expr: ast.expr, line: int) -> None:
        _report(self.result, [ast.unparse(expr)[:120]], kind, self.p, line)


def _assembles_agents(tree) -> bool:
    """The module builds a team or a GraphFlow, whose agents may be defined elsewhere (D35)."""
    return any(isinstance(node, ast.Call) and _last_name(node.func) in _TEAMS | {"DiGraphBuilder"}
               for node in ast.walk(tree))


def _team_members(tree, refs: _Refs) -> list[list[str]]:
    """Each team's participants: local agents and imported ones (D35). A participant list held
    in a variable is followed; what cannot be read (`participants=make()`, an inline agent) is
    reported as `dynamic_participants` / `dynamic_participant`."""
    groups = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _last_name(node.func) in _TEAMS):
            continue
        participants = node.args[0] if node.args else _kwarg(node, "participants")
        if participants is None:
            if any(kw.arg is None for kw in node.keywords):  # Team(**config)
                refs.report("dynamic_participants", node, node.lineno)
            continue
        if isinstance(participants, ast.Starred):  # Team(*agents)
            participants = participants.value
        elements, dynamic = _flatten_tool_exprs(participants, refs.lists)
        for detail in dynamic:
            _report(refs.result, [detail], "dynamic_participants", refs.p, node.lineno)
        members: list[str] = []
        for element in elements:
            target = refs.target(element)
            if target is None:
                refs.report("dynamic_participant", element, node.lineno)
            elif target not in members:
                members.append(target)
        if len(members) > 1:
            groups.append(members)
    return groups


def _graph_flow_edges(tree, refs: _Refs) -> list[tuple[str, str]]:
    """`DiGraphBuilder().add_edge(a, b)`: a and b are agents (local or imported, D35) or a local
    agent's name; anything else is a `dynamic_graph_edge`."""
    builders = set(_find_constructor_vars(tree, {"DiGraphBuilder"}))
    out = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_edge"
            and _chain_root(node.func.value) in builders
        ):
            continue
        ends = node.args[:2] if len(node.args) >= 2 else [
            _kwarg(node, "source"), _kwarg(node, "target")]
        source, target = (refs.target(end, names=True) if end is not None else None
                          for end in ends)
        if source is None or target is None:
            refs.report("dynamic_graph_edge", node, node.lineno)
        else:
            out.append((source, target))
    return out


def _chain_root(expr: ast.expr) -> str | None:
    """`builder.add_node(a).add_edge(...)`: the variable at the start of a method chain."""
    while isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        expr = expr.func.value
    return expr.id if isinstance(expr, ast.Name) else None


def _report(result, details, kind: str, p: Path, line: int) -> None:
    for detail in details:
        result.unresolved.append(Unresolved(kind=kind, detail=detail, file=str(p), line=line))
