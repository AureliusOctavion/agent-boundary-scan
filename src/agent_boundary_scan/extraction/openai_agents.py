"""OpenAI Agents SDK parser.

Parses agent graphs built with the OpenAI Agents SDK (`from agents import Agent`) — agents defined
as `Agent(name=..., tools=[...], handoffs=[...])`, function tools, and agent-to-agent handoffs.

  - `x = Agent(name="X", tools=[fn1, fn2], handoffs=[other_agent, handoff(third)])` (also
    `SandboxAgent(...)` and `RealtimeAgent(...)`, which take the same tools and handoffs)
    -> an AGENT node (id = the variable name), DELEGATION edges to each tool (bodies scanned
       interprocedurally), and CALL edges to each handoff target agent; also tools and handoffs
       set later (`x.tools = [...]`, `+= [...]`, `x.tools.append(y)`, `.insert(i, y)`,
       `.extend([...])`, the same for `x.handoffs`), on a local or an imported agent (D35), read
       like the constructor's lists; removals are ignored (an over-approximation). A `.tools`
       change on anything else is not agent wiring and is skipped (a `.handoffs` change on
       anything else is a `dynamic_handoff`);
  - `other.as_tool(tool_name="t", ...)` in `tools` -> a TOOL node `t` (else `<agent>.as_tool`)
    that delegates to the agent, so the sub-agent's tools are reachable (D27);
  - `SandboxAgent(capabilities=[Shell(), Filesystem()])` -> TOOL nodes `sandboxShell` /
    `sandboxFilesystem`, as in the JS parser (D25); no `capabilities`, or
    `Capabilities.default()`, is the SDK's default set (both);
  - `mcp_servers=[...]` and a `HostedMCPTool(...)` in `tools` -> `external_toolset`: those tools
    are not analyzed (D25, D27);
  - `function_tool(fn, ...)` called as a function, inline in `tools` or held in a variable
    (`shell = function_tool(run)`, also one bound in another scanned file and imported, D35) ->
    a TOOL node named by a literal `name_override=`, else by the function, whose body is `fn`'s;
    its `needs_approval=` and tool guardrails are read as the decorator's are. A first argument
    that is not a name (a lambda, `partial(...)`) gets what other tool wrappers give it;
  - `function_tool` (and `handoff`, `HostedMCPTool`) are matched through the module's imports
    (`common.framework_names`): `from agents import function_tool as ft` makes `@ft(...)` the
    decorator;
  - human approval (D19, D22): `@function_tool(needs_approval=True)` and
    `.as_tool(needs_approval=True)`; a function or other non-literal is `conditional_approval`;
  - tool guardrails (`@function_tool(tool_input_guardrails=[...])`, or the attribute set later)
    are boundaries. Agent-level `input_guardrails` / `output_guardrails` are not (D26): they run
    only on the first agent's user input and on the final answer, never on a tool result;
  - imported agents (D35): a handoff target, `x.handoffs` owner or `.as_tool` agent that is an
    imported name (`worker`, `w` for `import ... as w`, `mod.worker`) is recorded as an AgentRef
    and the edge targets the name as written; the pipeline pulls the defining file's agent in. A
    bare name neither local nor imported stays an edge to that name (`undeclared_node`, D32);
    anything else is a `dynamic_*` gap. In a module with a `from m import *`, a bare name the
    module never binds is taken to come from it (an AgentRef too). A tool node never takes the id
    of an imported name (`worker.as_tool(tool_name="worker")` -> `worker@line`), so a ref's edge
    endpoint is never a node of this file. `ExtractionResult.agents` maps each module-level agent
    variable to the node ids it may hold (every module-level agent binding, `if` / `try` branches
    included, unless an unconditional non-agent rebinding follows them all);
  - a variable bound to an agent more than once keeps every agent (later ones as `var@line`);
    references by name reach the first.

`Agent(...)` is ambiguous — CrewAI and Pydantic-AI reuse the name — so this parser only activates on
a file that imports from `agents` (the OpenAI SDK), to avoid mis-parsing those frameworks.

AST scan/link helpers, including `Agent(...)`-variable discovery, live in `extraction.common` —
shared with the CrewAI parser, the other consumer of the ambiguous `Agent` constructor name.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from agent_boundary_scan.extraction.common import (
    FrameworkNames,
    ImportTables,
    PyModule,
    _action_funcname,
    _add_node,
    _agent_target,
    _as_module,
    _ensure_tool_node,
    _find_agent_bindings,
    _find_constructor_vars,
    _flatten_tool_exprs,
    _import_tables,
    _index_list_vars,
    _is_import_name,
    _kwarg,
    _last_name,
    _link_imported_wrappers,
    _link_tools,
    _str_kwarg,
    _strict_dotted,
    framework_names,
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

    found = _find_agent_bindings(tree, _AGENT_CLASSES)
    agent_vars = found.first
    if not agent_vars:
        return ExtractionResult()

    funcdefs = module_symbols(module)
    lists = _index_list_vars(tree)
    result = ExtractionResult(agents=found.module)
    imports = _import_tables(tree)
    names = _Names.of(imports)
    refs = _Refs(agent_vars, imports, result, names)
    node_ids: set[str] = set()
    held = _find_constructor_vars(tree, names.function_tool)  # `shell = function_tool(run)`
    held_ids: dict[str, str] = {}  # such a variable -> its tool's id
    agent_ids = local_agent_ids(found)

    for agent_id, var, call in found.bindings:
        name = _str_kwarg(call, "name") or var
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

    approved: set[str] = set()
    guarded: set[str] = set()

    def marks(tool_id: str, call: ast.Call, file: Path) -> None:
        """`function_tool(fn, needs_approval=..., tool_input_guardrails=[...])`, read as the
        decorator's arguments are (D19, D22, D26)."""
        if _approval(_kwarg(call, "needs_approval"), tool_id, result, file, call.lineno):
            approved.add(tool_id)
        if any(_is_nonempty_list(_kwarg(call, kw)) for kw in _TOOL_GUARDRAIL_ATTRS):
            guarded.add(tool_id)

    def function_tool_call(agent_id: str, call: ast.Call, line: int) -> str | None:
        """`function_tool(fn, ...)` in a tool list: a TOOL node whose body is `fn`'s."""
        inner = (call.args[0] if call.args else None) or _kwarg(call, "func")
        override = _str_kwarg(call, "name_override")
        if not isinstance(inner, (ast.Name, ast.Attribute)):
            # A lambda, `partial(...)` or nothing: what other tool wrappers give it.
            elements = [inner] if inner is not None else []
            if inner is None:
                result.unresolved.append(Unresolved(
                    kind="dynamic_tool_ref", detail=ast.unparse(call)[:120], file=str(p),
                    line=line,
                ))
            _link_tools(agent_id, ast.List(elts=elements, ctx=ast.Load()), funcdefs, result,
                        node_ids, p, line, lists)
            tool_id = _action_funcname(inner) if inner is not None else None
        else:
            tool_id = override or _action_funcname(inner)
            if override and (override in agent_ids or _is_import_name(override, imports)):
                tool_id = f"{override}@{call.lineno}"  # never an agent's id (D35, as `as_tool`)
            _ensure_tool_node(tool_id, funcdefs, result, node_ids, p, line, site=inner,
                              name=_action_funcname(inner))
            result.edges.append(Edge(source=agent_id, target=tool_id, kind=EdgeKind.DELEGATION))
        if tool_id is not None:
            marks(tool_id, call, p)
        return tool_id

    def link_agent_tools(agent_id: str, tools: ast.expr, line: int) -> None:
        """One agent's tools, from `tools=[...]` or a list set or mutated later: the same
        element shapes either way."""
        elements, dynamic = _flatten_tool_exprs(tools, lists)
        for detail in dynamic:
            result.unresolved.append(Unresolved(
                kind="dynamic_tool_list", detail=detail, file=str(p), line=line
            ))
        hosted_mcp = [e for e in elements
                      if isinstance(e, ast.Call) and names.hosted_mcp.match(e.func)]
        _external_toolsets(ast.List(elts=hosted_mcp, ctx=ast.Load()), result, p, line)
        rest = []
        for e in elements:
            if e in hosted_mcp or _as_tool(agent_id, e, refs, node_ids, approved, p):
                continue
            var = e.id if isinstance(e, ast.Name) and e.id in held else None
            call = held.at(e) if var is not None else e
            if isinstance(call, ast.Call) and names.function_tool.match(call.func):
                tool_id = function_tool_call(agent_id, call, line)
                if var is not None and tool_id is not None:
                    held_ids.setdefault(var, tool_id)
                continue
            rest.append(e)
        kept, _, _ = _link_imported_wrappers(
            agent_id, ast.List(elts=rest, ctx=ast.Load()), module, names.function_tool, None,
            result, node_ids, p, line, name_kw="name_override", on_wrapper=marks)
        _link_tools(agent_id, kept, funcdefs, result, node_ids, p, line, lists)

    for agent_id, _, call in found.bindings:
        tools = _kwarg(call, "tools")
        if tools is not None:
            link_agent_tools(agent_id, tools, call.lineno)
        _link_handoffs(agent_id, _kwarg(call, "handoffs"), refs, p, call.lineno)
        _external_toolsets(_kwarg(call, "mcp_servers"), result, p, call.lineno)
        if _last_name(_ctor(call)) == "SandboxAgent":
            _sandbox_capabilities(agent_id, call, result, node_ids, p)
    for agent_id, added, line in _list_updates(tree, "tools", refs.target):
        link_agent_tools(agent_id, added, line)
    _handoff_updates(tree, refs, p)

    later = _guarded_tools(tree, names.function_tool)
    guarded |= later | {held_ids[var] for var in later if var in held_ids}
    approved |= _approved_tools(tree, result, p, names.function_tool)
    _imported_tool_marks(module, result, approved, guarded)
    for node in result.nodes:
        node.provenance.origin = _ORIGIN  # shared linker stamps a langgraph origin; normalize
        if node.kind is NodeKind.TOOL and node.id in guarded:
            node.has_sdk_guardrail = True
        if node.kind is NodeKind.TOOL and node.id in approved:
            node.is_interrupt_point = True  # a person approves each call (D19, D22)

    return result


@dataclass(frozen=True)
class _Refs:
    """What an agent reference in this file can name: a local agent variable, or an imported
    name (D35, recorded as an AgentRef)."""

    agent_vars: dict[str, ast.Call]
    imports: ImportTables
    result: ExtractionResult
    names: _Names

    def target(self, expr: ast.expr | None) -> str | None:
        return _agent_target(expr, self.agent_vars, self.imports, self.result)


@dataclass(frozen=True)
class _Names:
    """The SDK callables this parser matches, as one module names them (import aliases
    included, `common.framework_names`)."""

    function_tool: FrameworkNames
    hosted_mcp: FrameworkNames
    handoff: FrameworkNames

    @staticmethod
    def of(imports: ImportTables) -> _Names:
        return _Names(framework_names({"function_tool"}, imports),
                      framework_names({"HostedMCPTool"}, imports),
                      framework_names(_HANDOFF_WRAPPERS, imports))


def _as_tool(owner: str, element: ast.expr, refs: _Refs, node_ids: set[str],
             approved: set[str], p: Path) -> bool:
    """D27: `agent.as_tool(...)` -> a tool node delegating to that agent. False if not one.

    The agent is a local variable, an imported one (D35: `worker.as_tool`, `mod.worker.as_tool`),
    or another bare name, kept as an edge the pipeline reports as `undeclared_node` (D32). Any
    other expression (`self.worker.as_tool`, `make().as_tool`) is a `dynamic_tool_ref`."""
    if not (isinstance(element, ast.Call) and isinstance(element.func, ast.Attribute)
            and element.func.attr == "as_tool"):
        return False
    result = refs.result
    value = element.func.value
    agent = refs.target(value)
    if agent is None and isinstance(value, ast.Name):
        agent = value.id
    label = agent or _strict_dotted(value) or ast.unparse(value)[:60]
    named = _str_kwarg(element, "tool_name")
    tool_id = named or f"{label}.as_tool"
    if tool_id in node_ids or (named and _is_import_name(named, refs.imports)):
        # D35: never the id of an imported agent's edge endpoint (`worker.as_tool(tool_name=
        # "worker")`), which the pipeline must tell apart from this tool node.
        tool_id = f"{tool_id}@{element.lineno}"
    _add_node(result, node_ids, Node(
        id=tool_id, kind=NodeKind.TOOL, name=tool_id,
        provenance=Provenance(origin=_ORIGIN, file=str(p), line=element.lineno),
    ))
    result.edges.append(Edge(source=owner, target=tool_id, kind=EdgeKind.DELEGATION))
    if agent is not None:
        result.edges.append(Edge(source=tool_id, target=agent, kind=EdgeKind.DELEGATION))
    else:
        result.unresolved.append(Unresolved(
            kind="dynamic_tool_ref", detail=ast.unparse(element)[:120], file=str(p),
            line=element.lineno,
        ))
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


def _function_tool_decorators(tree: ast.AST, names: FrameworkNames):
    """(function name, `@function_tool(...)` call) for each decorated function; `names` is how
    the module names `function_tool` (`@ft(...)` for `function_tool as ft`)."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for deco in node.decorator_list:
                if isinstance(deco, ast.Call) and names.match(deco.func):
                    yield node, deco


def _approved_tools(tree: ast.AST, result: ExtractionResult, p: Path,
                    names: FrameworkNames) -> set[str]:
    """D22: tools declared with `@function_tool(needs_approval=True)`."""
    return {
        fn.name for fn, deco in _function_tool_decorators(tree, names)
        if _approval(_kwarg(deco, "needs_approval"), fn.name, result, p, deco.lineno)
    }


def _imported_tool_marks(module: PyModule, result: ExtractionResult, approved: set[str],
                         guarded: set[str]) -> None:
    """A tool whose body is in another scanned file (the 1.3 tool resolver located its node at its
    definition there) keeps the marks declared in that file: `@function_tool(needs_approval=...)`,
    `@function_tool(tool_input_guardrails=[...])`, or `tool.tool_input_guardrails = [...]` set
    there. Same rules as for a local tool; only where they are read changes."""
    if module.project is None:
        return
    here = str(module.path)
    for node in result.nodes:
        if node.kind is not NodeKind.TOOL or node.provenance.file == here:
            continue
        other = Path(node.provenance.file)
        try:
            tree = module.project.module(other).tree
        except (ValueError, OSError):
            continue
        funcdef = next((f for f in ast.walk(tree)
                        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and f.lineno == node.provenance.line), None)
        if funcdef is None:
            continue
        names = framework_names({"function_tool"}, _import_tables(tree))  # as that file names it
        for fn, deco in _function_tool_decorators(funcdef, names):
            if fn is funcdef and _approval(_kwarg(deco, "needs_approval"), node.id, result, other,
                                           deco.lineno):
                approved.add(node.id)
        if funcdef.name in _guarded_tools(tree, names):
            guarded.add(node.id)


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


def _guarded_tools(tree: ast.AST, names: FrameworkNames) -> set[str]:
    """Tool ids (or the variables holding a tool) that have an SDK tool guardrail attached."""
    guarded = {
        fn.name for fn, deco in _function_tool_decorators(tree, names)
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


def _link_handoffs(owner_id: str, expr: ast.expr | None, refs: _Refs, p: Path,
                   line: int) -> None:
    """Create agent-to-agent CALL edges for an Agent's handoffs=[...] list.

    A target is a local agent, an imported one (D35), or another bare name (kept as an edge, which
    the pipeline reports as `undeclared_node`, D32); anything else is a `dynamic_handoff`."""
    result = refs.result
    if expr is None:
        return
    if not isinstance(expr, (ast.List, ast.Tuple)):
        detail = ast.unparse(expr)[:120]
        result.unresolved.append(
            Unresolved(kind="dynamic_handoffs", detail=detail, file=str(p), line=line)
        )
        return
    for element in expr.elts:
        named = _handoff_target(element, refs.names.handoff)
        target = refs.target(named)
        if target is None and isinstance(named, ast.Name):
            target = named.id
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


def _handoff_updates(tree: ast.AST, refs: _Refs, p: Path) -> None:
    """Handoffs set after construction, the usual way to close a cycle between two agents:
    `x.handoffs = [...]`, `+= [...]`, `x.handoffs.append(y)`, `.insert(i, y)`, `.extend([...])`.
    Removals are ignored (an over-approximation, as for `tools`, see `_list_updates`). `x` may be an
    imported agent (D35: `leaf.handoffs.append(root)` closes a cycle across files); any other
    owner (`self.handoffs`, a parameter) cannot be followed and is a `dynamic_handoff`."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) or (isinstance(node, ast.AugAssign)
                                            and isinstance(node.op, ast.Add)):
            for target in getattr(node, "targets", None) or [node.target]:
                agent = _handoffs_owner(target, refs, p, node.lineno)
                if agent is not None:
                    _link_handoffs(agent, node.value, refs, p, node.lineno)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                node.func.attr in ("append", "insert", "extend"):
            agent = _handoffs_owner(node.func.value, refs, p, node.lineno)
            added = node.args[1:2] if node.func.attr == "insert" else node.args[:1]
            if agent is None or not added:
                continue
            if node.func.attr == "extend":
                _link_handoffs(agent, added[0], refs, p, node.lineno)
            else:
                _link_handoffs(agent, ast.List(elts=added, ctx=ast.Load()), refs, p, node.lineno)


def _list_updates(tree: ast.AST, attr: str, owner_of: Callable[[ast.expr], str | None]):
    """(agent id, added expression, line) for each change to an agent's list attribute `attr`
    after construction: `x.<attr> = [...]`, `x.<attr> += [...]`, `x.<attr>.append(y)`,
    `.insert(i, y)` (`y` as a one-element list) and `.extend(expr)`. Shared by the Google ADK
    parser (`tools`, `sub_agents`).

    `owner_of` names the agent `x` is (a local or an imported one, D35); any other receiver is
    skipped without a gap, since a non-agent object with a `.tools` list is not agent wiring (and
    library code does that). Over-approximation, so nothing is dropped: an assignment adds to what
    the constructor gave rather than replacing it, and removals (`.remove`, `.pop`, `.clear`,
    `del`) are ignored."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            pairs = [(target, node.value) for target in node.targets]
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add):
            pairs = [(node.target, node.value)]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                node.func.attr in ("append", "insert", "extend"):
            added = node.args[1:2] if node.func.attr == "insert" else node.args[:1]
            if not added:
                continue
            value = added[0] if node.func.attr == "extend" else ast.List(elts=added,
                                                                         ctx=ast.Load())
            pairs = [(node.func.value, value)]
        else:
            continue
        for target, value in pairs:
            if isinstance(target, ast.Attribute) and target.attr == attr:
                owner = owner_of(target.value)
                value = _without(value, ast.unparse(target))
                if owner is not None and value is not None:
                    yield owner, value, node.lineno


def _without(value: ast.expr, own: str) -> ast.expr | None:
    """`value` without references to the list being set (`own`, unparsed), already read where it
    was built: `x.tools = x.tools + [y]` or `[*x.tools, y]` adds `[y]`. None if nothing is left."""
    if ast.unparse(value) == own:
        return None
    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
        left, right = _without(value.left, own), _without(value.right, own)
        if left is None or right is None:
            return left or right
        return ast.BinOp(left=left, op=value.op, right=right)
    if isinstance(value, (ast.List, ast.Tuple)):
        return ast.List(elts=[e for e in value.elts if not (
            isinstance(e, ast.Starred) and ast.unparse(e.value) == own)], ctx=ast.Load())
    return value


def _handoffs_owner(expr: ast.expr, refs: _Refs, p: Path, line: int) -> str | None:
    """`agent.handoffs` -> that agent's id (a local or an imported agent). None if `expr` is not
    `<x>.handoffs`, or `x` cannot be followed (reported)."""
    if not (isinstance(expr, ast.Attribute) and expr.attr == "handoffs"):
        return None
    owner = refs.target(expr.value)
    if owner is None:
        refs.result.unresolved.append(Unresolved(
            kind="dynamic_handoff", detail=ast.unparse(expr)[:120], file=str(p), line=line,
        ))
    return owner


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


def _handoff_target(element: ast.expr, names: FrameworkNames) -> ast.expr | None:
    """The agent expression of a handoff: the element itself, or the agent a `handoff(agent, ...)`
    / `handoff(agent=...)` wraps (`realtime_handoff(...)` for a RealtimeAgent, same signature)."""
    if isinstance(element, ast.Call) and names.match(element.func):
        return element.args[0] if element.args else _kwarg(element, "agent")
    return element
