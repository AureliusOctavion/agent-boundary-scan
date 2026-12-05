"""Pydantic AI parser (verified against pydantic-ai-slim 2.79.0).

  - `agent = Agent(model, tools=[f, Tool(g, requires_approval=True)], toolsets=[...])` -> an AGENT
    node (id = the variable name) with DELEGATION edges to each tool; tool bodies are scanned like
    any function tool.
  - `@agent.tool` / `@agent.tool_plain` (bare or called with options) register the decorated
    function as one of `agent`'s tools. For `@agent.tool` the first parameter is the injected
    RunContext, which is not model input (excluded from taint by its annotation).
  - `requires_approval=True` (decorator or `Tool(...)`) and tools inside `ApprovalRequiredToolset`
    need human approval before they run: a human-in-the-loop boundary (decision D10).
  - `FunctionToolset([...])` / `FunctionToolset(tools=[...])` contribute their tools; any other
    toolset (MCP servers, external toolsets) cannot be seen statically and is reported.
  - A tool body calling `other_agent.run(...)` / `.run_sync(...)` / `.run_stream(...)` delegates to
    that agent (Pydantic AI's agent-delegation pattern): a CALL edge tool -> agent.

`Agent(...)` is ambiguous across frameworks, so this parser only runs on modules importing
`pydantic_ai` (see the parser registry in extraction/__init__.py).
"""

from __future__ import annotations

import ast
from pathlib import Path

from agent_boundary_scan.extraction.common import (
    PyModule,
    _add_node,
    _as_module,
    _find_agent_vars,
    _find_constructor_vars,
    _imports_any,
    _index_list_vars,
    _is_true,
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

_ORIGIN = "pydantic_ai"
_TOOL_WRAPPERS = frozenset({"Tool"})
_FUNCTION_TOOLSETS = frozenset({"FunctionToolset"})
_APPROVAL_TOOLSETS = frozenset({"ApprovalRequiredToolset"})
_DELEGATING_METHODS = frozenset({"run", "run_sync", "run_stream", "iter"})


def parse_pydantic_ai_source(path: str | Path | PyModule) -> ExtractionResult:
    """Parse a Pydantic AI file. Empty if it isn't one."""
    module = _as_module(path)
    p, tree = module.path, module.tree
    if not imports_pydantic_ai(tree):
        return ExtractionResult()
    agent_vars = _find_agent_vars(tree)
    if not agent_vars:
        return ExtractionResult()

    funcdefs = module_symbols(module)
    lists = _index_list_vars(tree)
    toolset_vars = _find_constructor_vars(tree, _FUNCTION_TOOLSETS | _APPROVAL_TOOLSETS)
    result = ExtractionResult()
    node_ids: set[str] = set()
    approved: set[str] = set()

    for var, call in agent_vars.items():
        _add_node(result, node_ids, Node(
            id=var, kind=NodeKind.AGENT, name=var,
            provenance=Provenance(origin=_ORIGIN, file=str(p), line=call.lineno),
        ))

    for var, call in agent_vars.items():
        tools, gated, dynamic = _unwrap_tools(_kwarg(call, "tools"), lists, _TOOL_WRAPPERS,
                                             "requires_approval")
        approved |= gated
        _report(result, dynamic, p, call.lineno)
        _link_tools(var, tools, funcdefs, result, node_ids, p, call.lineno, lists)
        for toolset in _toolset_elements(_kwarg(call, "toolsets"), toolset_vars, result, p,
                                         call.lineno):
            inner, needs_approval = toolset
            tools, gated, dynamic = _unwrap_tools(inner, lists, _TOOL_WRAPPERS,
                                                 "requires_approval")
            _report(result, dynamic, p, call.lineno)
            _link_tools(var, tools, funcdefs, result, node_ids, p, call.lineno, lists)
            names = {_name(e) for e in (tools.elts if tools is not None else [])}
            approved |= gated | (names - {None} if needs_approval else set())

    for owner, funcdef, decorator in _decorated_tools(tree, agent_vars):
        if decorator is not None and _is_true(_kwarg(decorator, "requires_approval")):
            approved.add(funcdef.name)
        line = funcdef.lineno
        _link_tools(owner, ast.List(elts=[ast.Name(id=funcdef.name)], ctx=ast.Load()),
                    funcdefs, result, node_ids, p, line, lists)
        for target in _delegated_agents(funcdef, agent_vars):
            result.edges.append(Edge(source=funcdef.name, target=target, kind=EdgeKind.CALL))

    for node in result.nodes:
        node.provenance.origin = _ORIGIN
        if node.kind is NodeKind.TOOL and node.id in approved:
            node.is_interrupt_point = True  # human approval before it runs (D10)
    return result


def imports_pydantic_ai(tree: ast.AST) -> bool:
    return _imports_any(tree, ("pydantic_ai",))


def _toolset_elements(expr, toolset_vars, result, p, line):
    """(tools expression, needs approval) per toolset; unknown toolsets are reported."""
    if expr is None:
        return []
    if not isinstance(expr, (ast.List, ast.Tuple)):
        _report(result, [ast.unparse(expr)[:120]], p, line, kind="external_toolset")
        return []
    out = []
    for element in expr.elts:
        out += _resolve_toolset(element, toolset_vars, result, p, line, approval=False)
    return out


def _resolve_toolset(element, toolset_vars, result, p, line, approval: bool):
    if isinstance(element, ast.Name) and element.id in toolset_vars:
        element = toolset_vars[element.id]
    if isinstance(element, ast.Call) and _last_name(element.func) in _APPROVAL_TOOLSETS:
        wrapped = element.args[0] if element.args else _kwarg(element, "wrapped")
        if wrapped is not None:
            return _resolve_toolset(wrapped, toolset_vars, result, p, line, approval=True)
    if isinstance(element, ast.Call) and _last_name(element.func) in _FUNCTION_TOOLSETS:
        tools = element.args[0] if element.args else _kwarg(element, "tools")
        return [(tools, approval)] if tools is not None else []
    _report(result, [ast.unparse(element)[:120]], p, line, kind="external_toolset")
    return []


def _decorated_tools(tree, agent_vars):
    """(agent var, function def, decorator call or None) for `@agent.tool` / `@agent.tool_plain`."""
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            call = decorator if isinstance(decorator, ast.Call) else None
            target = call.func if call is not None else decorator
            if (
                isinstance(target, ast.Attribute)
                and target.attr in ("tool", "tool_plain")
                and isinstance(target.value, ast.Name)
                and target.value.id in agent_vars
            ):
                yield target.value.id, node, call


def _delegated_agents(funcdef, agent_vars) -> list[str]:
    out = []
    for node in ast.walk(funcdef):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _DELEGATING_METHODS
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in agent_vars
            and node.func.value.id not in out
        ):
            out.append(node.func.value.id)
    return out


def _name(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return None


def _report(result, details, p: Path, line: int, kind: str = "dynamic_tool_list") -> None:
    for detail in details:
        result.unresolved.append(Unresolved(kind=kind, detail=detail, file=str(p), line=line))
