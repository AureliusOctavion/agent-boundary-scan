"""CrewAI parser.

Parses CrewAI crews (`from crewai import Agent, Crew`) — role-based agents with tools, grouped into
a crew, that collaborate via delegation.

  - `a = Agent(role="X", goal=..., tools=[...], allow_delegation=True)` -> an AGENT node (id = the
    variable name, display name = the role), DELEGATION edges to each tool (function tools scanned
    interprocedurally; built-in tool *classes* classified by the known-tool-class registry).
  - `Crew(agents=[a, b, c], ...)` groups agents. Each agent with `allow_delegation=True` gets
    agent-to-agent CALL edges to its coworkers in the same crew (CrewAI's delegate-to-coworker).
    A list held in a variable is followed; a member that cannot be (an inline `Agent(...)`, the
    `self.agents` of a `@CrewBase` class, `Crew(**config)`) is reported as `dynamic_crew_agent(s)`.
  - Imported members (D35): a member that is an imported name (`worker`, `w` for
    `import ... as w`, `mod.worker`) is recorded as an AgentRef and takes part in the coworker
    edges under the name as written; the pipeline pulls the defining file's agent in. Its
    `allow_delegation` is set in a file this parser cannot read, so it is over-approximated both
    ways: the crew's delegating agents get CALL -> it, AND it gets CALL -> every other member.
    With a `from m import *`, a bare name the module never binds counts as imported.
    `ExtractionResult.agents` maps each module-level agent variable to the node ids it may hold
    (see `common.AgentVars`); a variable bound to an agent more than once keeps every agent
    (later ones as `var@line`), references by name reaching the first.

`Agent(...)` is ambiguous across frameworks, so this parser only activates on a file that imports
from `crewai`. Task/context data-flow chaining is out of scope for v1.

AST scan/link helpers, including `Agent(...)`-variable discovery, live in `extraction.common` —
shared with the OpenAI Agents SDK parser, the other consumer of the ambiguous `Agent` constructor
name.
"""

from __future__ import annotations

import ast
from pathlib import Path

from agent_boundary_scan.extraction.common import (
    ImportTables,
    ListIndex,
    PyModule,
    _add_node,
    _agent_target,
    _as_module,
    _find_agent_bindings,
    _flatten_tool_exprs,
    _import_tables,
    _index_list_vars,
    _kwarg,
    _last_name,
    _link_tools,
    _str_kwarg,
    local_agent_ids,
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

_ORIGIN = "crewai"


def parse_crewai_source(path: str | Path | PyModule) -> ExtractionResult:
    """Parse a CrewAI file. Empty result if it isn't one (no `crewai` import / no Agent)."""
    module = _as_module(path)  # a path, or a module already parsed by parse_python_source
    p, tree = module.path, module.tree

    if not _imports_crewai(tree):
        return ExtractionResult()

    found = _find_agent_bindings(tree, {"Agent"})
    agent_vars = found.first
    crews = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and _last_name(node.func) == "Crew"]
    if not agent_vars and not crews:
        return ExtractionResult()  # a crew of imported agents still has edges (D35)

    funcdefs = module_symbols(module)
    lists = _index_list_vars(tree)
    result = ExtractionResult(agents=found.module)
    node_ids: set[str] = set()

    for agent_id, var, call in found.bindings:
        name = _str_kwarg(call, "role") or var
        _add_node(
            result,
            node_ids,
            Node(
                id=agent_id,
                kind=NodeKind.AGENT,
                name=name,
                provenance=Provenance(origin=_ORIGIN, file=str(p), line=call.lineno),
            ),
        )

    for agent_id, _, call in found.bindings:
        _link_tools(
            agent_id, _kwarg(call, "tools"), funcdefs, result, node_ids, p, call.lineno, lists
        )

    imports = _import_tables(tree)
    # By node id, every binding: a rebound import's local agent is `var@line` (AgentTable.ids).
    delegating = {agent_id for agent_id, _, call in found.bindings
                  if _bool_kwarg(call, "allow_delegation")}
    local_ids = local_agent_ids(found)
    for crew in crews:
        local, imported = _crew_members(crew, agent_vars, local_ids, imports, lists, result, p)
        _link_delegation(local, imported, delegating, result)

    for node in result.nodes:
        node.provenance.origin = _ORIGIN

    return result


def _link_delegation(local: list[str], imported: list[str], delegating: set[str],
                     result: ExtractionResult) -> None:
    """Agents with allow_delegation=True delegate to their coworkers in the same crew. An
    imported member's `allow_delegation` is set in a file this parser cannot read, so it is taken
    to delegate (an over-approximation, D35)."""
    members = local + imported
    for source in members:
        if source in delegating or source in imported:
            for target in members:
                if target != source:
                    result.edges.append(Edge(source=source, target=target, kind=EdgeKind.CALL))


def _crew_members(crew: ast.Call, agent_vars: dict[str, ast.Call], local_ids: set[str],
                  imports: ImportTables, lists: ListIndex, result: ExtractionResult, p: Path
                  ) -> tuple[list[str], list[str]]:
    """(local agent ids, imported names) of a `Crew(agents=[...])`; a list held in a variable is
    followed. A member that is neither (an inline `Agent(...)`, `self.agents` of a `@CrewBase`
    class) is reported: `dynamic_crew_agents` for the list, `dynamic_crew_agent` for an element."""
    expr = _kwarg(crew, "agents")
    if expr is None:
        if any(kw.arg is None for kw in crew.keywords):  # Crew(**config)
            _report(result, "dynamic_crew_agents", ast.unparse(crew), p, crew.lineno)
        return [], []
    elements, dynamic = _flatten_tool_exprs(expr, lists)
    for detail in dynamic:
        _report(result, "dynamic_crew_agents", detail, p, crew.lineno)
    local: list[str] = []
    imported: list[str] = []
    for element in elements:
        target = _agent_target(element, agent_vars, imports, result)
        if target is None:
            _report(result, "dynamic_crew_agent", ast.unparse(element), p, crew.lineno)
        elif target in local_ids:
            if target not in local:
                local.append(target)
        elif target not in imported:
            imported.append(target)
    return local, imported


def _report(result: ExtractionResult, kind: str, detail: str, p: Path, line: int) -> None:
    result.unresolved.append(Unresolved(kind=kind, detail=detail[:120], file=str(p), line=line))


def _imports_crewai(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "crewai" or node.module.startswith("crewai"):
                return True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "crewai" or alias.name.startswith("crewai"):
                    return True
    return False


def _bool_kwarg(call: ast.Call, key: str) -> bool:
    value = _kwarg(call, key)
    return isinstance(value, ast.Constant) and value.value is True
