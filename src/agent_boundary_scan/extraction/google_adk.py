"""Google ADK parser (verified against google-adk 2.16.0).

  - `a = Agent(name=..., tools=[...], sub_agents=[...], code_executor=..., before_tool_callback=f)`
    (`Agent` is an alias of `LlmAgent`) -> an AGENT node with DELEGATION edges to its tools and
    sub-agents (a sub-agent's output returns to its parent, like a tool's).
  - Workflow agents `SequentialAgent` / `ParallelAgent` / `LoopAgent` take `sub_agents` too.
  - `FunctionTool(fn, require_confirmation=True)`: a human confirms each call, a human-in-the-loop
    boundary (D10). `AgentTool(agent=x)` makes agent `x` callable as a tool: a CALL edge.
  - Built-in `google_search`, `url_context`, `load_web_page`, `enterprise_web_search` bring in
    untrusted web content (classified as sources by name).
  - `before_tool_callback` can inspect and block every tool call of that agent: a declared
    guardrail (D5) on the agent and its tools, trusted as declared, implementation not verified.
  - `code_executor=X(...)` -> a TOOL node for the executor, CODE_EXEC even when sandboxed (D11).
  - Toolsets (`McpToolset`, `GmailToolset`, ... any `*Toolset`) cannot be seen statically and are
    reported.

Only runs on modules importing `google.adk`.
"""

from __future__ import annotations

import ast
from pathlib import Path

from agent_boundary_scan.extraction.common import (
    PyModule,
    _add_node,
    _as_module,
    _find_constructor_vars,
    _imports_any,
    _index_list_vars,
    _kwarg,
    _last_name,
    _link_tools,
    _str_kwarg,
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

_ORIGIN = "google_adk"
_AGENTS = frozenset({"Agent", "LlmAgent", "SequentialAgent", "ParallelAgent", "LoopAgent"})
_TOOL_WRAPPERS = frozenset({"FunctionTool"})


def parse_google_adk_source(path: str | Path | PyModule) -> ExtractionResult:
    """Parse a Google ADK file. Empty if it isn't one."""
    module = _as_module(path)
    p, tree = module.path, module.tree
    if not imports_google_adk(tree):
        return ExtractionResult()
    agent_vars = _find_constructor_vars(tree, _AGENTS)
    if not agent_vars:
        return ExtractionResult()

    funcdefs = module_symbols(module)
    lists = _index_list_vars(tree)
    wrapped = _find_constructor_vars(tree, _TOOL_WRAPPERS | {"AgentTool"})
    imported = {
        a.asname or a.name
        for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
        for a in node.names
    }
    result = ExtractionResult()
    node_ids: set[str] = set()
    approved: set[str] = set()
    guarded_agents: set[str] = set()

    for var, call in agent_vars.items():
        _add_node(result, node_ids, Node(
            id=var, kind=NodeKind.AGENT, name=_str_kwarg(call, "name") or var,
            provenance=Provenance(origin=_ORIGIN, file=str(p), line=call.lineno),
        ))

    for var, call in agent_vars.items():
        line = call.lineno
        tools, gated, dynamic = _unwrap_tools(_kwarg(call, "tools"), lists, _TOOL_WRAPPERS,
                                             "require_confirmation", bound=wrapped)
        approved |= gated
        _report(result, dynamic, "dynamic_tool_list", p, line)
        kept = []
        for element in tools.elts if tools is not None else []:
            if isinstance(element, ast.Name) and element.id in wrapped:
                element = wrapped[element.id]  # e.g. `t = AgentTool(agent=x)`
            if isinstance(element, ast.Call) and _last_name(element.func) == "AgentTool":
                target = _kwarg(element, "agent") or (element.args[0] if element.args else None)
                if isinstance(target, ast.Name) and target.id in agent_vars:
                    result.edges.append(Edge(source=var, target=target.id, kind=EdgeKind.CALL))
                else:
                    _report(result, [ast.unparse(element)[:120]],
                            _agent_ref_kind(target, imported, "dynamic_tool_ref"), p, line)
                continue
            if isinstance(element, ast.Call) and (_last_name(element.func) or "").endswith(
                    "Toolset"):
                _report(result, [ast.unparse(element)[:120]], "external_toolset", p, line)
                continue
            kept.append(element)
        _link_tools(var, ast.List(elts=kept, ctx=ast.Load()), funcdefs, result, node_ids, p,
                    line, lists)

        subs = _kwarg(call, "sub_agents")
        if isinstance(subs, (ast.List, ast.Tuple)):
            for element in subs.elts:
                if isinstance(element, ast.Name) and element.id in agent_vars:
                    result.edges.append(Edge(source=var, target=element.id,
                                             kind=EdgeKind.DELEGATION))
                else:
                    _report(result, [ast.unparse(element)[:120]],
                            _agent_ref_kind(element, imported, "dynamic_sub_agent"), p, line)
        elif subs is not None:
            _report(result, [ast.unparse(subs)[:120]], "dynamic_sub_agent", p, line)

        executor = _kwarg(call, "code_executor")
        executor_class = (
            _last_name(executor.func) if isinstance(executor, ast.Call)
            else lists.instances.get(executor.id) if isinstance(executor, ast.Name) else None
        )
        if executor_class:
            exec_id = f"{var}.{executor_class}"
            _add_node(result, node_ids, Node(
                id=exec_id, kind=NodeKind.TOOL, name=executor_class,
                description="code executor (runs model-written code)",
                provenance=Provenance(origin=_ORIGIN, file=str(p), line=line),
            ))
            result.edges.append(Edge(source=var, target=exec_id, kind=EdgeKind.DELEGATION))

        callback = _kwarg(call, "before_tool_callback")
        if callback is not None and not (isinstance(callback, ast.Constant)
                                         and callback.value is None):
            guarded_agents.add(var)

    guarded = set(guarded_agents)
    for edge in result.edges:  # the callback runs before every tool call of the guarded agent
        if edge.source in guarded_agents and edge.kind is EdgeKind.DELEGATION:
            guarded.add(edge.target)
    for node in result.nodes:
        node.provenance.origin = _ORIGIN
        if node.kind is NodeKind.TOOL and node.id in approved:
            node.is_interrupt_point = True  # require_confirmation=True (D10)
        if node.id in guarded:
            node.has_sdk_guardrail = True  # before_tool_callback (D5)
    return result


def imports_google_adk(tree: ast.AST) -> bool:
    return _imports_any(tree, ("google.adk",))


def _agent_ref_kind(expr, imported: set[str], default: str) -> str:
    """`cross_file_agent` for an agent imported from another module (its graph lives in that file;
    joining graphs across files is roadmap Phase 6), else the given kind."""
    if isinstance(expr, ast.Name) and expr.id in imported:
        return "cross_file_agent"
    return default


def _report(result, details, kind: str, p: Path, line: int) -> None:
    for detail in details:
        result.unresolved.append(Unresolved(kind=kind, detail=detail, file=str(p), line=line))
