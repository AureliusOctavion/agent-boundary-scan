"""OpenAI Agents SDK parser.

Parses agent graphs built with the OpenAI Agents SDK (`from agents import Agent`) — agents defined
as `Agent(name=..., tools=[...], handoffs=[...])`, function tools, and agent-to-agent handoffs.

  - `x = Agent(name="X", tools=[fn1, fn2], handoffs=[other_agent, handoff(third)])` (also
    `SandboxAgent(...)` and `RealtimeAgent(...)`, which take the same tools and handoffs)
    -> an AGENT node (id = the variable name), DELEGATION edges to each tool (bodies scanned
       interprocedurally), and CALL edges to each handoff target agent; also handoffs set later
       (`x.handoffs = [...]`, `x.handoffs.append(y)`, `.extend([...])`);
  - `other.as_tool(tool_name="t", ...)` in `tools` -> a TOOL node `t` (else `<agent>.as_tool`)
    that delegates to the agent, so the sub-agent's tools are reachable (D27);
  - `SandboxAgent(capabilities=[Shell(), Filesystem()])` -> TOOL nodes `sandboxShell` /
    `sandboxFilesystem`, as in the JS parser (D25); no `capabilities`, or
    `Capabilities.default()`, is the SDK's default set (both);
  - `mcp_servers=[...]` and a `HostedMCPTool(...)` in `tools` -> `external_toolset`: those tools
    are not analyzed (D25, D27);
  - human approval (D19, D22): `@function_tool(needs_approval=True)` and
    `.as_tool(needs_approval=True)`; a function or other non-literal is `conditional_approval`;
  - tool guardrails (`@function_tool(tool_input_guardrails=[...])`, or the attribute set later)
    are boundaries. Agent-level `input_guardrails` / `output_guardrails` are not (D26): they run
    only on the first agent's user input and on the final answer, never on a tool result.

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
    _find_constructor_vars,
    _flatten_tool_exprs,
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
# `SandboxAgent` subclasses `Agent`; `RealtimeAgent` shares its tools and handoffs (AgentBase).
# Verified in openai-agents-python 2c98a7a (src/agents/sandbox, src/agents/realtime).
_AGENT_CLASSES = frozenset({"Agent", "SandboxAgent", "RealtimeAgent"})


def parse_openai_agents_source(path: str | Path | PyModule) -> ExtractionResult:
    """Parse an OpenAI Agents SDK file. Empty if it isn't one (no `agents` import / no Agent)."""
    module = _as_module(path)  # a path, or a module already parsed by parse_python_source
    p, tree = module.path, module.tree

    if not _imports_agents_sdk(tree):
        return ExtractionResult()

    agent_vars = _find_constructor_vars(tree, _AGENT_CLASSES)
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

    approved: set[str] = set()
    for var, call in agent_vars.items():
        tools = _kwarg(call, "tools")
        if tools is not None:
            elements, dynamic = _flatten_tool_exprs(tools, lists)
            for detail in dynamic:
                result.unresolved.append(Unresolved(
                    kind="dynamic_tool_list", detail=detail, file=str(p), line=call.lineno
                ))
            hosted_mcp = [e for e in elements
                          if isinstance(e, ast.Call) and _last_name(e.func) == "HostedMCPTool"]
            _external_toolsets(ast.List(elts=hosted_mcp, ctx=ast.Load()), result, p, call.lineno)
            rest = [e for e in elements if e not in hosted_mcp
                    and not _as_tool(var, e, result, node_ids, approved, p)]
            _link_tools(var, ast.List(elts=rest, ctx=ast.Load()), funcdefs, result, node_ids, p,
                        call.lineno, lists)
        _link_handoffs(var, _kwarg(call, "handoffs"), result, p, call.lineno)
        _external_toolsets(_kwarg(call, "mcp_servers"), result, p, call.lineno)
        if _last_name(_ctor(call)) == "SandboxAgent":
            _sandbox_capabilities(var, call, result, node_ids, p)
    _handoff_updates(tree, agent_vars, result, p)

    guarded = _guarded_tools(tree)
    approved |= _approved_tools(tree, result, p)
    for node in result.nodes:
        node.provenance.origin = _ORIGIN  # shared linker stamps a langgraph origin; normalize
        if node.kind is NodeKind.TOOL and node.id in guarded:
            node.has_sdk_guardrail = True
        if node.kind is NodeKind.TOOL and node.id in approved:
            node.is_interrupt_point = True  # a person approves each call (D19, D22)

    return result


def _as_tool(owner: str, element: ast.expr, result: ExtractionResult, node_ids: set[str],
             approved: set[str], p: Path) -> bool:
    """D27: `agent.as_tool(...)` -> a tool node delegating to that agent. False if not one."""
    if not (isinstance(element, ast.Call) and isinstance(element.func, ast.Attribute)
            and element.func.attr == "as_tool" and isinstance(element.func.value, ast.Name)):
        return False
    agent = element.func.value.id
    tool_id = _str_kwarg(element, "tool_name") or f"{agent}.as_tool"
    if tool_id in node_ids:
        tool_id = f"{tool_id}@{element.lineno}"
    _add_node(result, node_ids, Node(
        id=tool_id, kind=NodeKind.TOOL, name=tool_id,
        provenance=Provenance(origin=_ORIGIN, file=str(p), line=element.lineno),
    ))
    result.edges.append(Edge(source=owner, target=tool_id, kind=EdgeKind.DELEGATION))
    result.edges.append(Edge(source=tool_id, target=agent, kind=EdgeKind.DELEGATION))
    if _approval(_kwarg(element, "needs_approval"), tool_id, result, p, element.lineno):
        approved.add(tool_id)
    return True


def _approval(setting: ast.expr | None, tool_id: str, result: ExtractionResult, p: Path,
              line: int) -> bool:
    """D19: True only for a literal `needs_approval=True`; anything not a literal bool is decided
    at run time and reported as `conditional_approval`."""
    if setting is None:
        return False
    if isinstance(setting, ast.Constant) and isinstance(setting.value, bool):
        return setting.value
    result.unresolved.append(Unresolved(
        kind="conditional_approval", detail=f"{tool_id}: needs_approval decided at run time",
        file=str(p), line=line,
    ))
    return False


def _function_tool_decorators(tree: ast.AST):
    """(function name, `@function_tool(...)` call) for each decorated function."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for deco in node.decorator_list:
                if isinstance(deco, ast.Call) and _last_name(deco.func) == "function_tool":
                    yield node, deco


def _approved_tools(tree: ast.AST, result: ExtractionResult, p: Path) -> set[str]:
    """D22: tools declared with `@function_tool(needs_approval=True)`."""
    return {
        fn.name for fn, deco in _function_tool_decorators(tree)
        if _approval(_kwarg(deco, "needs_approval"), fn.name, result, p, deco.lineno)
    }


def _external_toolsets(expr: ast.expr | None, result: ExtractionResult, p: Path,
                       line: int) -> None:
    """D27: MCP servers attached to an agent supply tools this scan cannot see."""
    if expr is None:
        return
    elements = expr.elts if isinstance(expr, (ast.List, ast.Tuple)) else [expr]
    for element in elements:
        result.unresolved.append(Unresolved(
            kind="external_toolset", detail=ast.unparse(element)[:120], file=str(p), line=line,
        ))


# Tool guardrails run on that tool's arguments / result, so they sit on the path: a decorator
# argument (`@function_tool(tool_input_guardrails=[...])`) or an attribute set later
# (`tool.tool_input_guardrails = [...]`). Agent-level guardrails do not (D26).
_TOOL_GUARDRAIL_ATTRS = ("tool_input_guardrails", "tool_output_guardrails")


def _guarded_tools(tree: ast.AST) -> set[str]:
    """Tool ids that have an SDK tool guardrail attached."""
    guarded = {
        fn.name for fn, deco in _function_tool_decorators(tree)
        if any(_is_nonempty_list(_kwarg(deco, kw)) for kw in _TOOL_GUARDRAIL_ATTRS)
    }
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


def _handoff_updates(tree: ast.AST, agent_vars: dict[str, ast.Call], result: ExtractionResult,
                     p: Path) -> None:
    """Handoffs set after construction, the usual way to close a cycle between two agents:
    `x.handoffs = [...]`, `x.handoffs.append(y)`, `x.handoffs.extend([...])`."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                agent = _handoffs_owner(target, agent_vars)
                if agent is not None:
                    _link_handoffs(agent, node.value, result, p, node.lineno)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            agent = _handoffs_owner(node.func.value, agent_vars)
            if agent is not None and node.func.attr == "append" and node.args:
                _link_handoffs(agent, ast.List(elts=node.args[:1], ctx=ast.Load()), result, p,
                               node.lineno)
            elif agent is not None and node.func.attr == "extend" and node.args:
                _link_handoffs(agent, node.args[0], result, p, node.lineno)


def _handoffs_owner(expr: ast.expr, agent_vars: dict[str, ast.Call]) -> str | None:
    """`agent.handoffs` for an agent of this file -> that agent's id."""
    if (isinstance(expr, ast.Attribute) and expr.attr == "handoffs"
            and isinstance(expr.value, ast.Name) and expr.value.id in agent_vars):
        return expr.value.id
    return None


_HANDOFF_WRAPPERS = frozenset({"handoff", "realtime_handoff"})

# SandboxAgent capabilities that expose tools, as the TS parser names them (D25, classified by
# name); the others (Compaction, Memory, Skills) add none. Verified in openai-agents-python 2c98a7a:
# `Capabilities.default()` is `[Filesystem(), Shell(), Compaction()]`, also an agent's default.
_SANDBOX_CAPABILITIES = {"Shell": "sandboxShell", "Filesystem": "sandboxFilesystem"}


def _ctor(call: ast.Call) -> ast.expr:
    """The constructor of `Name(...)` or of a generic `Name[T](...)`."""
    return call.func.value if isinstance(call.func, ast.Subscript) else call.func


def _sandbox_capabilities(agent: str, call: ast.Call, result: ExtractionResult,
                          node_ids: set[str], p: Path) -> None:
    """SandboxAgent `capabilities=[Shell(), Filesystem(), ...]` -> TOOL nodes `sandboxShell` /
    `sandboxFilesystem`, one per agent; no `capabilities` or `Capabilities.default()` -> both."""
    value = _kwarg(call, "capabilities")
    default = value is None or (
        isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
        and value.func.attr == "default" and _last_name(value.func.value) == "Capabilities"
    )
    if default:
        names = sorted(_SANDBOX_CAPABILITIES.values())
    elif isinstance(value, (ast.List, ast.Tuple)):
        names = [_SANDBOX_CAPABILITIES[n] for e in value.elts if isinstance(e, ast.Call)
                 and (n := _last_name(e.func)) in _SANDBOX_CAPABILITIES]
        for element in value.elts:
            if not isinstance(element, ast.Call):
                result.unresolved.append(Unresolved(kind="dynamic_tool_list",
                                                    detail=ast.unparse(element)[:120],
                                                    file=str(p), line=call.lineno))
    else:
        result.unresolved.append(Unresolved(kind="dynamic_tool_list",
                                            detail=ast.unparse(value)[:120],
                                            file=str(p), line=call.lineno))
        return
    for name in names:
        tool_id = name if name not in node_ids else f"{name}@{call.lineno}"
        _add_node(result, node_ids, Node(
            id=tool_id, kind=NodeKind.TOOL, name=name,
            provenance=Provenance(origin=_ORIGIN, file=str(p), line=call.lineno),
        ))
        result.edges.append(Edge(source=agent, target=tool_id, kind=EdgeKind.DELEGATION))


def _handoff_target(element: ast.expr) -> str | None:
    """A handoff target: a bare agent variable, or handoff(agent, ...) / handoff(agent=...)
    wrapping one (`realtime_handoff(...)` for a RealtimeAgent, same signature)."""
    if isinstance(element, ast.Name):
        return element.id
    if isinstance(element, ast.Call) and _last_name(element.func) in _HANDOFF_WRAPPERS:
        first = element.args[0] if element.args else _kwarg(element, "agent")
        if isinstance(first, ast.Name):
            return first.id
    return None
