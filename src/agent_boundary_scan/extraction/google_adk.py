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
  - Imported agents (D35): a `sub_agents` element or `AgentTool(agent=x)` naming an imported agent
    (`x`, `w` for `import ... as w`, `mod.x`) is recorded as an AgentRef, with the edge it makes
    for a local agent (DELEGATION / CALL) targeting the name as written; the pipeline pulls the
    defining file's agent in, and reports `cross_file_agent` only when that fails. Anything else is
    `dynamic_sub_agent` / `dynamic_tool_ref`. With a `from m import *`, a bare name the module
    never binds counts as imported. `ExtractionResult.agents` maps each module-level agent
    variable to the node ids it may hold (see `common.AgentVars`); a variable bound to an agent
    more than once keeps every agent (later ones as `var@line`), references by name reaching the
    first.
  - A `FunctionTool(fn, require_confirmation=True)` bound in another scanned file and imported
    into `tools=[...]` is linked as a local one (`common._link_imported_wrappers`); one that
    cannot be followed is an `unresolved_tool` gap.

Only runs on modules importing `google.adk`.
"""

from __future__ import annotations

import ast
from pathlib import Path

from agent_boundary_scan.extraction.common import (
    PyModule,
    _add_node,
    _agent_target,
    _as_module,
    _find_agent_bindings,
    _find_constructor_vars,
    _import_tables,
    _imports_any,
    _index_list_vars,
    _kwarg,
    _last_name,
    _link_imported_wrappers,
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
    found = _find_agent_bindings(tree, _AGENTS)
    agent_vars = found.first
    if not agent_vars:
        return ExtractionResult()

    funcdefs = module_symbols(module)
    lists = _index_list_vars(tree)
    wrapped = _find_constructor_vars(tree, _TOOL_WRAPPERS | {"AgentTool"})
    imports = _import_tables(tree)
    result = ExtractionResult(agents=found.module)
    node_ids: set[str] = set()
    approved: set[str] = set()
    guarded_agents: set[str] = set()

    for agent_id, var, call in found.bindings:
        _add_node(result, node_ids, Node(
            id=agent_id, kind=NodeKind.AGENT, name=_str_kwarg(call, "name") or var,
            provenance=Provenance(origin=_ORIGIN, file=str(p), line=call.lineno),
        ))

    for var, _, call in found.bindings:  # `var` is the agent's node id from here on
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
                target = _agent_target(
                    _kwarg(element, "agent") or (element.args[0] if element.args else None),
                    agent_vars, imports, result)
                if target is not None:
                    result.edges.append(Edge(source=var, target=target, kind=EdgeKind.CALL))
                else:
                    _report(result, [ast.unparse(element)[:120]], "dynamic_tool_ref", p, line)
                continue
            if isinstance(element, ast.Call) and (_last_name(element.func) or "").endswith(
                    "Toolset"):
                _report(result, [ast.unparse(element)[:120]], "external_toolset", p, line)
                continue
            kept.append(element)
        rest, gated, _ = _link_imported_wrappers(
            var, ast.List(elts=kept, ctx=ast.Load()), module, _TOOL_WRAPPERS,
            "require_confirmation", result, node_ids, p, line)
        approved |= gated
        _link_tools(var, rest, funcdefs, result, node_ids, p, line, lists)

        subs = _kwarg(call, "sub_agents")
        if isinstance(subs, (ast.List, ast.Tuple)):
            for element in subs.elts:
                target = _agent_target(element, agent_vars, imports, result)
                if target is not None:
                    result.edges.append(Edge(source=var, target=target,
                                             kind=EdgeKind.DELEGATION))
                else:
                    _report(result, [ast.unparse(element)[:120]], "dynamic_sub_agent", p, line)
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


def _report(result, details, kind: str, p: Path, line: int) -> None:
    for detail in details:
        result.unresolved.append(Unresolved(kind=kind, detail=detail, file=str(p), line=line))
