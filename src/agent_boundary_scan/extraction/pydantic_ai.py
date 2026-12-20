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
    that agent (Pydantic AI's agent-delegation pattern): a CALL edge tool -> agent, whichever way
    the tool is attached (decorator, `tools=[...]`, a FunctionToolset), for bodies in this file.
    The run may also be in a helper the body calls, followed like `_scan_body` (bounded; a helper
    in another scanned file whose agent this file cannot name is a `cross_file_agent` gap).
  - Imported agents (D35, an extension of the approved positions): that `other_agent` may be an
    imported name (`worker`, `w` for `import ... as w`, `mod.worker`; `.iter` only for a local
    agent), and `@worker.tool` may register a tool on an imported agent. Either is recorded as an
    AgentRef, the edge targeting the name as written; the pipeline pulls the defining file's agent
    in. A `.run` receiver is a *weak* ref (`conn.run(sql)` is common: silent when the name leads
    outside the scanned code) and only `name` / `mod.name` receivers count, plus a longer
    `pkg.mod.x.run_sync(...)` only when the project index resolves `pkg.mod.x` to a binding in a
    scanned module (`anyio.lowlevel.x.run` stays silent). `ExtractionResult.agents` maps each
    module-level agent variable to the node ids it may hold; a variable bound to an agent more
    than once keeps every agent (later ones as `var@line`), references by name reaching the
    first.
  - `t = Tool(fn, requires_approval=True)` held in a variable is unwrapped like an inline one,
    and so is one bound in another scanned file and imported here (`_link_imported_wrappers`).

`Agent(...)` is ambiguous across frameworks, so this parser only runs on modules importing
`pydantic_ai` (see the parser registry in extraction/__init__.py).
"""

from __future__ import annotations

import ast
from pathlib import Path

from agent_boundary_scan.extraction.common import (
    _MAX_INTERPROC_FUNCS,
    ImportTables,
    PyModule,
    Symbols,
    _add_agent_ref,
    _add_node,
    _agent_target,
    _as_module,
    _dotted_name,
    _find_agent_bindings,
    _find_constructor_vars,
    _import_tables,
    _imported_name,
    _imports_any,
    _index_list_vars,
    _is_true,
    _kwarg,
    _last_name,
    _link_imported_wrappers,
    _link_tools,
    _local_agent_id,
    _resolve_call,
    _strict_dotted,
    _unwrap_tools,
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
    found = _find_agent_bindings(tree, {"Agent"})
    agent_vars = found.first
    imports = _import_tables(tree)
    decorated = list(_decorated_tools(tree, agent_vars, imports))
    if not agent_vars and not decorated:
        return ExtractionResult()  # tools registered on an imported agent still count (D35)

    funcdefs = module_symbols(module)
    lists = _index_list_vars(tree)
    toolset_vars = _find_constructor_vars(tree, _FUNCTION_TOOLSETS | _APPROVAL_TOOLSETS)
    wrapped = _find_constructor_vars(tree, _TOOL_WRAPPERS)  # `t = Tool(fn, ...)`; tools=[t]
    result = ExtractionResult(agents=found.module)
    node_ids: set[str] = set()
    approved: set[str] = set()

    for agent_id, var, call in found.bindings:
        _add_node(result, node_ids, Node(
            id=agent_id, kind=NodeKind.AGENT, name=var,
            provenance=Provenance(origin=_ORIGIN, file=str(p), line=call.lineno),
        ))

    for var, _, call in found.bindings:  # `var` is the agent's node id from here on
        tools, gated, dynamic = _unwrap_tools(_kwarg(call, "tools"), lists, _TOOL_WRAPPERS,
                                             "requires_approval", bound=wrapped)
        approved |= gated
        _report(result, dynamic, p, call.lineno)
        tools, gated, _ = _link_imported_wrappers(var, tools, module, _TOOL_WRAPPERS,
                                                  "requires_approval", result, node_ids, p,
                                                  call.lineno)
        approved |= gated
        _link_tools(var, tools, funcdefs, result, node_ids, p, call.lineno, lists)
        for toolset in _toolset_elements(_kwarg(call, "toolsets"), toolset_vars, result, p,
                                         call.lineno):
            inner, needs_approval = toolset
            tools, gated, dynamic = _unwrap_tools(inner, lists, _TOOL_WRAPPERS,
                                                 "requires_approval", bound=wrapped)
            _report(result, dynamic, p, call.lineno)
            tools, imported_gated, linked = _link_imported_wrappers(
                var, tools, module, _TOOL_WRAPPERS, "requires_approval", result, node_ids, p,
                call.lineno)
            _link_tools(var, tools, funcdefs, result, node_ids, p, call.lineno, lists)
            names = {_name(e) for e in (tools.elts if tools is not None else [])} | linked
            approved |= gated | imported_gated | (names - {None} if needs_approval else set())

    local_ids = local_agent_ids(found)
    for owner, funcdef, decorator, at in decorated:
        if owner not in local_ids:
            _add_agent_ref(result, owner, at)
        if decorator is not None and _is_true(_kwarg(decorator, "requires_approval")):
            approved.add(funcdef.name)
        line = funcdef.lineno
        _link_tools(owner, ast.List(elts=[ast.Name(id=funcdef.name)], ctx=ast.Load()),
                    funcdefs, result, node_ids, p, line, lists)

    # A tool body running another agent delegates to it, however the tool was attached: a
    # decorator, `tools=[...]`, `Tool(...)` or a FunctionToolset. Only bodies defined in this file
    # are read here: a name in another file's body refers to that file's imports.
    agent_ids = {agent_id for agent_id, _, _ in found.bindings} | {o for o, _, _, _ in decorated}
    tools_of_agents = sorted({e.target for e in result.edges
                              if e.kind is EdgeKind.DELEGATION and e.source in agent_ids})
    for tool in tools_of_agents:
        funcdef = dict.get(funcdefs, tool)
        if funcdef is None:
            continue
        for target in _delegated_agents(funcdef, agent_vars, imports, result, funcdefs):
            result.edges.append(Edge(source=tool, target=target, kind=EdgeKind.CALL))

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


def _decorated_tools(tree, agent_vars, imports: ImportTables):
    """(agent, function def, decorator call or None, decorator line) per `@agent.tool[_plain]`.

    `agent` is a local agent variable, or an imported name (D35: tools registered from this file
    on an agent defined in another, `@mod.agent.tool` included)."""
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            call = decorator if isinstance(decorator, ast.Call) else None
            target = call.func if call is not None else decorator
            if not (isinstance(target, ast.Attribute) and target.attr in ("tool", "tool_plain")):
                continue
            if (local := _local_agent_id(target.value, agent_vars)) is not None:
                yield local, node, call, target.lineno
            elif (name := _imported_name(target.value, imports)) is not None:
                yield name, node, call, target.lineno


# D35: what an imported agent is run with. `iter` stays local-only: it is a common method name, and
# an imported object's `.iter(...)` is far more often something else.
_IMPORTED_DELEGATING_METHODS = frozenset({"run", "run_sync", "run_stream"})


def _agent_shaped(receiver: ast.expr, imports: ImportTables) -> bool:
    """Could `receiver` of an imported `.run(...)` name an agent? Only `name` and `mod.name`: a
    receiver rooted at an imported module with two or more parts after it
    (`pkg.sub.worker.run_sync`, `anyio.lowlevel.x.run`) is far more often a library call."""
    dotted = _strict_dotted(receiver)
    if dotted is None:
        return False
    parts = dotted.split(".")
    return not (parts[0] in imports.modules and len(parts) >= 3)


def _delegated_agents(funcdef, agent_vars, imports: ImportTables, result: ExtractionResult,
                      funcdefs) -> list[str]:
    """Agents a tool body runs: `other.run(...)` / `.run_sync` / `.run_stream` (`.iter` too for a
    local agent), on a local agent or an imported one (D35, recorded as an AgentRef). A bare
    module (`subprocess.run`) is not an agent (see `_imported_name`).

    An imported receiver is a *weak* ref (AgentRef.weak): `conn.run(sql)`, `client.run(...)` on
    an imported object is common, so the pipeline stays silent when the name leads outside the
    scanned code, and reports only a name that resolves into it but is not an agent. Its shape
    is limited to `name` / `mod.name` (`_agent_shaped`), or a longer `pkg.mod.name` that the
    project index resolves to a binding in a scanned module (`_scanned_binding`).

    The run may be in a helper the tool calls, as `_scan_body` follows them: bare-name calls,
    `self.` methods and imported functions (`Symbols.resolve`), with a visited set and the same
    `_MAX_INTERPROC_FUNCS` bound. The walk is `_scan_body`'s, call for call, so when the bound
    runs out the tool node already carries its `analysis_limit` gap (no second one). A helper in
    this file is read with the rules above. A helper in another scanned file is read with its
    own module's agents and imports (`_ForeignHelpers`); the agent it runs becomes an edge only
    when this file can name the same binding, else a `cross_file_agent` gap at the helper's
    call."""
    out: list[str] = []
    home = funcdefs.scope_of(funcdef) if isinstance(funcdefs, Symbols) else funcdefs
    foreign = _ForeignHelpers(home, agent_vars, result, funcdef.lineno)
    visited: set[int] = set()
    # (function, the dotted module path this file reaches its module by; "" for this file,
    # None when it is reached through an imported name and cannot be written from here)
    worklist: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str | None]] = [(funcdef, "")]
    while worklist and len(visited) < _MAX_INTERPROC_FUNCS:
        current, prefix = worklist.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        scope = funcdefs.scope_of(current) if isinstance(funcdefs, Symbols) else funcdefs
        local = scope is home
        for node in ast.walk(current):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute):
                if local:
                    target = _local_target(func, agent_vars, imports, result, home)
                else:
                    target = foreign.target(func, scope, prefix, current, node.lineno)
                if target is not None and target not in out:
                    out.append(target)
            qualified = _dotted_name(func)
            callee, _ = _resolve_call(funcdefs, qualified, current)
            if callee is None or id(callee) in visited:
                continue
            callee_scope = funcdefs.scope_of(callee) if isinstance(funcdefs, Symbols) else scope
            if callee_scope is scope:
                worklist.append((callee, prefix))
            elif prefix is not None and qualified is not None and "." in qualified:
                worklist.append((callee, ".".join(filter(None, [prefix,
                                                                qualified.rpartition(".")[0]]))))
            else:
                worklist.append((callee, None))
    return out


def _local_target(func: ast.Attribute, agent_vars, imports: ImportTables,
                  result: ExtractionResult, home) -> str | None:
    """The agent a `.run*` call in this file's code delegates to (the body's rules, see above)."""
    value, method = func.value, func.attr
    if (local := _local_agent_id(value, agent_vars)) is not None:
        return local if method in _DELEGATING_METHODS else None
    if method not in _IMPORTED_DELEGATING_METHODS:
        return None
    if _agent_shaped(value, imports):
        return _agent_target(value, agent_vars, imports, result, weak=True)
    dotted = _strict_dotted(value)
    if dotted is not None and _scanned_binding(home, dotted, []) is not None:
        _add_agent_ref(result, dotted, getattr(value, "lineno", None), weak=True)
        return dotted
    return None


def _scanned_binding(sym, name: str, gaps: list[Unresolved]) -> tuple[Path, str] | None:
    """(file, variable) of the module-level binding `name` refers to in module `sym`, when it is
    in the scanned code (`ProjectIndex.resolve_binding`), else None; a standalone parse has no
    project and resolves nothing. The index's gaps for this lookup are put in `gaps`, not
    reported: the caller decides which of them are this reference's."""
    project = getattr(sym, "project", None)
    if project is None or sym.path is None:
        return None
    saved, project.gaps = project.gaps, []
    try:
        return project.resolve_binding(sym, name)
    finally:
        gaps.extend(project.gaps)
        project.gaps = saved


class _ForeignHelpers:
    """Delegation in a helper defined in another scanned file, read with that module's names.

    The receiver is taken as an agent by the body's rules applied to its own module: a local
    `Agent(...)` of a Pydantic AI module (any delegating method), or an imported name of an
    agent shape (`run` / `run_sync` / `run_stream`, weak). Its binding is found through the
    project index; it becomes an edge only when this file can write a name that resolves to that
    same binding (the dotted module path the helper was called by, a name this file imports, or
    one of this file's own agents), since an AgentRef is resolved in the file that records it.
    Otherwise it is a `cross_file_agent` gap at the helper's call, never dropped. A weak receiver
    whose binding is outside the scanned code is silent, as it is in a tool body."""

    def __init__(self, home, agent_vars, result: ExtractionResult, line: int) -> None:
        self._home = home
        self._agent_vars = agent_vars
        self._result = result
        self._line = line  # where a ref found through a helper is located: the tool's def
        self._tables: dict[Path, tuple[set[str], ImportTables]] = {}

    def target(self, func: ast.Attribute, scope, prefix: str | None, helper,
               line: int) -> str | None:
        dotted = _strict_dotted(func.value)
        if dotted is None or scope.path is None or scope.project is None:
            return None
        agents, imports = self._names(scope)
        strong = dotted in agents
        if strong:
            if func.attr not in _DELEGATING_METHODS:
                return None
        elif func.attr not in _IMPORTED_DELEGATING_METHODS or (
            _imported_name(func.value, imports) is None
        ):
            return None
        gaps: list[Unresolved] = []
        binding = _scanned_binding(scope, dotted, gaps)
        unbound = Unresolved(kind="unresolved_import", detail=dotted, file=str(scope.path))
        if binding is None and not strong and not _agent_shaped(func.value, imports):
            return None  # a library-looking chain that leads nowhere scanned: silent, as today
        for gap in gaps:  # the reference's own import problem, as the pipeline reports it
            if not (gap == unbound and not strong) and gap not in self._result.unresolved:
                self._result.unresolved.append(gap)
        if binding is None:
            return None
        name = self._name_here(binding, dotted, prefix)
        if name is None:
            gap = Unresolved(kind="cross_file_agent",
                             detail=f"{dotted}: run by helper {helper.name} for a tool in "
                                    f"{self._home.path.name}, which cannot name it; not followed",
                             file=str(scope.path), line=line)
            if gap not in self._result.unresolved:
                self._result.unresolved.append(gap)
            return None
        if name not in self._agent_vars:
            _add_agent_ref(self._result, name, self._line, weak=not strong)
        return name

    def _names(self, scope) -> tuple[set[str], ImportTables]:
        if scope.path not in self._tables:
            try:
                tree = scope.project.module(scope.path).tree
            except (ValueError, OSError):
                tree = ast.Module(body=[], type_ignores=[])
            agents = (set(_find_agent_bindings(tree, {"Agent"}).first)
                      if imports_pydantic_ai(tree) else set())
            self._tables[scope.path] = (agents, _import_tables(tree))
        return self._tables[scope.path]

    def _name_here(self, binding: tuple[Path, str], dotted: str, prefix: str | None) -> str | None:
        """A name this file can write for `binding`, checked by resolving it here."""
        if binding[0] == self._home.path and binding[1] in self._agent_vars:
            return binding[1]
        candidates = [f"{prefix}.{dotted}"] if prefix else []
        candidates += sorted(self._home.imports)
        for name in candidates:
            if _scanned_binding(self._home, name, []) == binding:
                return name
        return None


def _name(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return None


def _report(result, details, p: Path, line: int, kind: str = "dynamic_tool_list") -> None:
    for detail in details:
        result.unresolved.append(Unresolved(kind=kind, detail=detail, file=str(p), line=line))
