"""OpenAI Agents SDK parser.

Parses agent graphs built with the OpenAI Agents SDK (`from agents import Agent`) — agents defined
as `Agent(name=..., tools=[...], handoffs=[...])`, function tools, and agent-to-agent handoffs.

  - `x = Agent(name="X", tools=[fn1, fn2], handoffs=[other_agent, handoff(third)])`
    -> an AGENT node (id = the variable name), DELEGATION edges to each tool (bodies scanned
       interprocedurally), and CALL edges to each handoff target agent.

`Agent(...)` is ambiguous — CrewAI and Pydantic-AI reuse the name — so this parser only activates on
a file that imports from `agents` (the OpenAI SDK), to avoid mis-parsing those frameworks.

AST scan/link helpers, including `Agent(...)`-variable discovery, live in `extraction.common` —
shared with the CrewAI parser, the other consumer of the ambiguous `Agent` constructor name.
"""

from __future__ import annotations

import ast
from pathlib import Path

from agent_boundary_scan.extraction.common import (
    PyModule,
    _add_node,
    _as_module,
    _find_agent_vars,
    _index_list_vars,
    _kwarg,
    _last_name,
    _link_tools,
    _str_kwarg,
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

_ORIGIN = "openai_agents"


def parse_openai_agents_source(path: str | Path | PyModule) -> ExtractionResult:
    """Parse an OpenAI Agents SDK file. Empty if it isn't one (no `agents` import / no Agent)."""
    module = _as_module(path)  # a path, or a module already parsed by parse_python_source
    p, tree = module.path, module.tree

    if not _imports_agents_sdk(tree):
        return ExtractionResult()

    agent_vars = _find_agent_vars(tree)
    if not agent_vars:
        return ExtractionResult()

    funcdefs = module_symbols(module)
    lists = _index_list_vars(tree)
    result = ExtractionResult()
    node_ids: set[str] = set()

    for var, call in agent_vars.items():
        name = _str_kwarg(call, "name") or var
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
        _link_tools(
            var, _kwarg(call, "tools"), funcdefs, result, node_ids, p, call.lineno, lists
        )
        _link_handoffs(var, _kwarg(call, "handoffs"), result, p, call.lineno)

    guarded = _guarded_nodes(tree, agent_vars)
    for node in result.nodes:
        node.provenance.origin = _ORIGIN  # shared linker stamps a langgraph origin; normalize
        if node.id in guarded:
            node.has_sdk_guardrail = True

    return result


# Guardrail hooks: agent-level (Agent(input_guardrails=/output_guardrails=)) and tool-level
# (`tool.tool_input_guardrails = [...]` / `.tool_output_guardrails = [...]` attribute assignments).
_AGENT_GUARDRAIL_KWARGS = ("input_guardrails", "output_guardrails")
_TOOL_GUARDRAIL_ATTRS = ("tool_input_guardrails", "tool_output_guardrails")


def _guarded_nodes(tree: ast.AST, agent_vars: dict[str, ast.Call]) -> set[str]:
    """Node ids that have an SDK guardrail attached (agent kwarg or tool attribute assignment)."""
    guarded: set[str] = set()
    for var, call in agent_vars.items():
        if any(_is_nonempty_list(_kwarg(call, kw)) for kw in _AGENT_GUARDRAIL_KWARGS):
            guarded.add(var)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (
                isinstance(target, ast.Attribute)
                and target.attr in _TOOL_GUARDRAIL_ATTRS
                and isinstance(target.value, ast.Name)
            ):
                guarded.add(target.value.id)
    return guarded


def _is_nonempty_list(expr: ast.expr | None) -> bool:
    return isinstance(expr, (ast.List, ast.Tuple)) and bool(expr.elts)


# Packages whose own `Agent` constructor shares the name with the OpenAI Agents SDK's.
_OTHER_AGENT_FRAMEWORKS = ("crewai", "pydantic_ai", "google.adk", "autogen_agentchat")


def _imports_agents_sdk(tree: ast.AST) -> bool:
    """The module imports the OpenAI Agents SDK (`agents`) and its `Agent` is not another
    framework's: an ADK or Pydantic AI app with its own local `agents` package is not an OpenAI
    Agents app."""
    imports_sdk = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            module = node.module
            names = {a.asname or a.name for a in node.names}
            from_sdk = module == "agents" or module.startswith("agents.")
            if from_sdk and names & {"Agent", "*"}:
                return True  # `Agent` itself comes from the SDK
            imports_sdk = imports_sdk or from_sdk
            other = any(module == f or module.startswith(f + ".") for f in _OTHER_AGENT_FRAMEWORKS)
            if other and "Agent" in names:
                return False  # `Agent` is another framework's
        elif isinstance(node, ast.Import) and any(
            a.name == "agents" or a.name.startswith("agents.") for a in node.names
        ):
            imports_sdk = True
    return imports_sdk


def _link_handoffs(
    owner_id: str, expr: ast.expr | None, result: ExtractionResult, p: Path, line: int
) -> None:
    """Create agent-to-agent CALL edges for an Agent's handoffs=[...] list."""
    if expr is None:
        return
    if not isinstance(expr, (ast.List, ast.Tuple)):
        detail = ast.unparse(expr)[:120]
        result.unresolved.append(
            Unresolved(kind="dynamic_handoffs", detail=detail, file=str(p), line=line)
        )
        return
    for element in expr.elts:
        target = _handoff_target(element)
        if target is None:
            result.unresolved.append(
                Unresolved(
                    kind="dynamic_handoff",
                    detail=ast.unparse(element)[:120],
                    file=str(p),
                    line=line,
                )
            )
            continue
        result.edges.append(Edge(source=owner_id, target=target, kind=EdgeKind.CALL))


def _handoff_target(element: ast.expr) -> str | None:
    """A handoff target: a bare agent variable, or handoff(agent, ...) wrapping one."""
    if isinstance(element, ast.Name):
        return element.id
    if isinstance(element, ast.Call) and _last_name(element.func) == "handoff" and element.args:
        first = element.args[0]
        if isinstance(first, ast.Name):
            return first.id
    return None
