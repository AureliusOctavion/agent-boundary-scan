"""CrewAI parser.

Parses CrewAI crews (`from crewai import Agent, Crew`) — role-based agents with tools, grouped into
a crew, that collaborate via delegation.

  - `a = Agent(role="X", goal=..., tools=[...], allow_delegation=True)` -> an AGENT node (id = the
    variable name, display name = the role), DELEGATION edges to each tool (function tools scanned
    interprocedurally; built-in tool *classes* classified by the known-tool-class registry).
  - `Crew(agents=[a, b, c], ...)` groups agents. Each agent with `allow_delegation=True` gets
    agent-to-agent CALL edges to its coworkers in the same crew (CrewAI's delegate-to-coworker).

`Agent(...)` is ambiguous across frameworks, so this parser only activates on a file that imports
from `crewai`. Task/context data-flow chaining is out of scope for v1.

NOTE: the AST scan/link helpers are imported from the langgraph module; a future refactor should
lift them into a shared extraction._scan module.
"""

from __future__ import annotations

import ast
from pathlib import Path

from agent_boundary_scan.extraction.langgraph import (
    _add_node,
    _const_str,
    _index_funcdefs,
    _last_name,
    _link_tools,
)
from agent_boundary_scan.ir import (
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
)

_ORIGIN = "crewai"


def parse_crewai_source(path: str | Path) -> ExtractionResult:
    """Parse a CrewAI file. Empty result if it isn't one (no `crewai` import / no Agent)."""
    p = Path(path)
    src = p.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, filename=str(p))
    except SyntaxError as exc:
        raise ValueError(f"{p}: could not parse Python source: {exc}") from exc

    if not _imports_crewai(tree):
        return ExtractionResult()

    agent_vars = _find_agent_vars(tree)
    if not agent_vars:
        return ExtractionResult()

    funcdefs = _index_funcdefs(tree)
    result = ExtractionResult()
    node_ids: set[str] = set()

    for var, call in agent_vars.items():
        name = _str_kwarg(call, "role") or var
        _add_node(
            result,
            node_ids,
            Node(
                id=var,
                kind=NodeKind.AGENT,
                name=name,
                provenance=Provenance(origin=_ORIGIN, file=str(p), line=call.lineno),
            ),
        )

    for var, call in agent_vars.items():
        _link_tools(var, _kwarg(call, "tools"), funcdefs, result, node_ids, p, call.lineno)

    _link_delegation(tree, agent_vars, result)

    for node in result.nodes:
        node.provenance.origin = _ORIGIN

    return result


def _link_delegation(
    tree: ast.AST, agent_vars: dict[str, ast.Call], result: ExtractionResult
) -> None:
    """Agents with allow_delegation=True delegate to their coworkers in the same crew."""
    delegating = {var for var, call in agent_vars.items() if _bool_kwarg(call, "allow_delegation")}
    if not delegating:
        return
    for crew_agents in _find_crew_agent_groups(tree, agent_vars):
        for source in crew_agents:
            if source not in delegating:
                continue
            for target in crew_agents:
                if target != source:
                    result.edges.append(Edge(source=source, target=target, kind=EdgeKind.CALL))


def _find_crew_agent_groups(
    tree: ast.AST, agent_vars: dict[str, ast.Call]
) -> list[list[str]]:
    groups: list[list[str]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _last_name(node.func) == "Crew"):
            continue
        agents_expr = _kwarg(node, "agents")
        if not isinstance(agents_expr, (ast.List, ast.Tuple)):
            continue
        members = [
            element.id
            for element in agents_expr.elts
            if isinstance(element, ast.Name) and element.id in agent_vars
        ]
        if members:
            groups.append(members)
    return groups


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


def _find_agent_vars(tree: ast.AST) -> dict[str, ast.Call]:
    out: dict[str, ast.Call] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and _last_name(node.value.func) == "Agent"
        ):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out.setdefault(target.id, node.value)
    return out


def _kwarg(call: ast.Call, key: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == key:
            return kw.value
    return None


def _str_kwarg(call: ast.Call, key: str) -> str | None:
    value = _kwarg(call, key)
    return _const_str(value) if value is not None else None


def _bool_kwarg(call: ast.Call, key: str) -> bool:
    value = _kwarg(call, key)
    return isinstance(value, ast.Constant) and value.value is True
