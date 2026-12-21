"""LangGraph source parser.

AST-walks Python source for statically-visible graph construction and emits IR nodes/edges plus
`Unresolved` entries for anything too dynamic to resolve. Framework-agnostic AST/scan/link helpers
live in `extraction.common`; this module holds only the LangGraph-specific construction handling.

Resolved patterns:
  - `g = StateGraph(...)` / `MessageGraph(...)`  -> track builder variable names
  - `g.add_node("name", fn)` / `g.add_node(fn)`  -> AGENT node (name from literal or fn name)
  - `g.add_edge("a", "b")` / `add_edge(START, "a")`    -> CALL edge (START/END -> sentinel ids)
  - `g.add_conditional_edges("a", router, {..: "b"})`  -> CALL edges to each literal path_map target
    (a list or tuple path map, `["b", "c"]`, is read the same way: its elements are the targets)

Tool wiring (an AGENT node linked to its TOOL nodes with DELEGATION edges):
  - `ToolNode([t1, t2])` registered as a node action
  - `create_react_agent(model, [t1, t2])` / `create_agent(model, tools=[...])`, as a node action,
    assigned to a variable then added, or standing alone as the whole app
  - `llm.bind_tools([t1, t2])` inside a node function body

Modern multi-agent control flow:
  - `Command(goto="agent")` / `Send("worker", ...)` -> CALL edge to the target (via common)
  - `compile(interrupt_before=[...], interrupt_after=[...])` -> marks those nodes as HITL boundaries

Human approval of a prebuilt agent's tools (D19, D22): `create_agent(middleware=[
HumanInTheLoopMiddleware(interrupt_on={"tool": True | {...}})])` and `create_react_agent(...,
interrupt_before=["tools"])`. Approval is per agent, so a tool counts as approved only if every
agent in the file that uses it approves it. An `interrupt_on` entry that is not a literal (decided
elsewhere) does not count and is reported (`conditional_approval`).

Graphs and gaps (roadmap Phase 6a):
  - D33: each builder is its own graph. Nodes and edges added through it carry `graph =
    "<file>:<line>"`, the latest assignment of its variable before the call in the innermost scope
    that assigns it; a builder that is a function parameter has no key and stays with its file
    (`pipeline._graph_units` joins a file's graphs whenever an edge crosses them). Interrupts and
    approvals are per builder.
  - D32: an action is read through `partial` / `RunnableCallable` / `RunnableLambda`, a `ToolNode`
    variable and a lambda (scanned as a function); anything else with no readable body
    (`agents["x"].run`, a compiled graph whose builder is not traced) is reported as
    `unresolved_node_action`, never left silent.

Compiled subgraphs (roadmap Phase 6b, D34): a node whose action is a compiled graph (`b.compile()`,
a variable assigned one, or one imported from another scanned file) records that builder's key in
`Node.subgraph`; a node or tool whose body (or a helper it calls) runs one (`g.invoke(...)` and
friends) records it in `Node.invokes_subgraphs`. The pipeline inlines both (`pipeline.
_inline_subgraphs`). `create_react_agent` / `create_agent` results are agents, not compiled graphs.
A graph run through a container (`GRAPHS["ops"].invoke(...)`) is resolved when the container is a
module dict literal read with a literal key, and is otherwise `unresolved_node_action` if the
container holds a compiled graph (`_CompiledGraphs._subscripted`). A builder compiled in another
scanned file (`from graph_def import builder; builder.compile()`) counts among its compile sites
(`compile_sites`, combined in `pipeline._combine_compiles`).

Swarm handoffs (Phase 8a, D40): langgraph-swarm `create_handoff_tool(agent_name="x")` in an
agent's tools is a CALL edge to agent `x` (matched by `name=`), not a tool (`_SwarmHandoffs`). The
edge is marked `handoff` (D41), so the D38 ReAct filter does not drop a swarm loop.
langgraph-supervisor (`create_supervisor`, its `create_handoff_tool`, `create_forward_message_tool`)
is not modeled: each call is an `unmodeled_framework` gap (`_supervisor_gaps`), and its tools in an
agent's tools make no TOOL node.

Node/tool bodies are scanned interprocedurally (local helpers included) — see common._scan_body.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from agent_boundary_scan.extraction.common import (
    _MAX_INTERPROC_FUNCS,
    FrameworkNames,
    ListIndex,
    PyModule,
    Symbols,
    _action_definition,
    _action_funcname,
    _add_node,
    _as_module,
    _const_str,
    _definition,
    _dotted_name,
    _edge_endpoint,
    _find_constructor_vars,
    _flatten_tool_exprs,
    _import_tables,
    _index_list_vars,
    _kwarg,
    _last_name,
    _link_control_handoffs,
    _link_tools,
    _name_match,
    _own_walk,
    _resolve_call,
    _scan_body,
    _str_kwarg,
    _unresolved,
    framework_names,
    module_symbols,
)
from agent_boundary_scan.extraction.project import _imports_of
from agent_boundary_scan.ir import (
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
    Unresolved,
)

_BUILDER_CTORS = frozenset({"StateGraph", "MessageGraph"})
# Prebuilt agent factories that bind a tool list to a model. `create_react_agent` (langgraph) is
# deprecated in favor of `create_agent` (langchain); both take tools as arg 2 / `tools=`.
_AGENT_FACTORIES = frozenset({"create_react_agent", "create_agent"})


def parse_langgraph_source(path: str | Path | PyModule) -> ExtractionResult:
    """Parse a LangGraph Python source file into an ExtractionResult.

    Raises ValueError if the file is not syntactically valid Python.
    """
    module = _as_module(path)  # a path, or a module already parsed by parse_python_source
    p, tree = module.path, module.tree

    funcdefs = module_symbols(module)
    lists = _index_list_vars(tree)
    builder_vars = _find_builder_vars(tree)
    builder_keys = _builder_keys(tree, p)
    factory_vars = _find_factory_vars(tree)  # var name -> the create_*agent Call it was assigned
    supervisor = _PackageCalls(tree, _SUPERVISOR_PACKAGE, _SUPERVISOR_FUNCTIONS)
    # Framework callables matched through the imports (`from langgraph.prebuilt import ToolNode
    # as TN`), so an alias keeps its meaning (an aliased approval middleware still approves).
    imports = _import_tables(tree)
    names = framework_names(_FRAMEWORK_CALLABLES, imports)
    locals_ = _LocalValues(
        factories=factory_vars,
        tool_nodes=_find_constructor_vars(tree, framework_names({"ToolNode"}, imports)),
        subgraphs=_CompiledGraphs(module, funcdefs, builder_keys),
        handoffs=_SwarmHandoffs(tree, supervisor, names),
        names=names,
    )

    result = ExtractionResult()
    result.unresolved.extend(_supervisor_gaps(supervisor, tree, p))
    # D33: node ids are unique per builder, and everything a builder call adds is tagged with that
    # builder's key, so two graphs built in one file are analyzed apart. None: builder not traced.
    ids_by_graph: dict[str | None, set[str]] = defaultdict(set)
    consumed_factory_vars: set[str] = set()
    compile_interrupts: dict[str | None, list[set[str]]] = defaultdict(list)
    agent_factories: dict[tuple[str | None, str], ast.Call] = {}  # (graph, agent id) -> its call

    for call in ast.walk(tree):
        if not _is_builder_call(call, builder_vars):
            continue
        key = builder_keys.get(id(call))
        first_node, first_edge = len(result.nodes), len(result.edges)
        method = call.func.attr  # type: ignore[union-attr]
        if method == "add_node":
            factory = _handle_add_node(
                call, funcdefs, lists, locals_, consumed_factory_vars, result, ids_by_graph[key], p
            )
            if factory is not None:
                agent_factories.setdefault((key, factory[0]), factory[1])
        elif method == "add_edge":
            _handle_add_edge(call, result, p)
        elif method == "add_conditional_edges":
            _handle_conditional_edges(call, result, p)
        elif method == "compile":
            compile_interrupts[key].append(_compile_interrupt_nodes(call))
        for node in result.nodes[first_node:]:
            node.graph = key
        for edge in result.edges[first_edge:]:
            edge.graph = key

    # Standalone `agent = create_react_agent(model, tools)` used as the app itself, never wired into
    # a StateGraph node. Skip any factory var already consumed by an add_node above.
    for var, factory_call in factory_vars.items():
        if var in consumed_factory_vars or any(var in ids for ids in ids_by_graph.values()):
            continue
        _handle_factory_agent(
            var, factory_call, funcdefs, lists, locals_, result, ids_by_graph[None], p
        )
        agent_factories.setdefault((None, var), factory_call)
    locals_.handoffs.resolve(agent_factories, result)

    # D34: a tool whose body runs a compiled graph delegates to it, as an agent node's body does.
    for node in result.nodes:
        if node.kind is NodeKind.TOOL:
            funcdef = funcdefs.get(node.id)
            if funcdef is not None:
                node.invokes_subgraphs, unknown = locals_.subgraphs.invoked(funcdef, funcdefs)
                result.unresolved.extend(
                    Unresolved(kind="unresolved_node_action",
                               detail=f"{node.id}: invokes compiled subgraph {expr}",
                               file=node.provenance.file, line=node.provenance.line)
                    for expr in unknown
                )

    # Nodes named in compile(interrupt_before/after=[...]) are human-in-the-loop pause points, in
    # the graph that builder compiles: if every compile of it pauses there (a builder compiled once
    # with interrupts and once without runs the node unpaused through the second graph).
    interrupt_points = {
        key: _paused_everywhere(sites) for key, sites in compile_interrupts.items()
    }
    for node in result.nodes:
        if node.id in interrupt_points.get(node.graph, ()):
            node.is_interrupt_point = True
    _apply_tool_approvals(agent_factories, result, p, names)

    return result


# --------------------------------------------------------------------------- discovery helpers


@dataclass
class _LocalValues:
    """Variables of the file a node action can name: `x = create_agent(...)`, `x = ToolNode([...])`
    and `x = builder.compile()` (a compiled subgraph)."""

    factories: dict[str, ast.Call]
    tool_nodes: dict[str, ast.Call]
    subgraphs: _CompiledGraphs
    handoffs: _SwarmHandoffs
    names: FrameworkNames  # ToolNode, action wrappers and approval configs, through the imports


def _builder_assignments(tree: ast.AST) -> list[tuple[ast.AST, str]]:
    """(assignment, variable) for each `g = StateGraph(...)` / `g: T = StateGraph(...)`."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if isinstance(value, ast.Call) and _last_name(value.func) in _BUILDER_CTORS:
            out.extend((node, t.id) for t in targets if isinstance(t, ast.Name))
    return out


def _find_builder_vars(tree: ast.AST) -> set[str]:
    """Names bound to a StateGraph/MessageGraph instance, e.g. the `g` in `g = StateGraph(S)`."""
    return {var for _, var in _builder_assignments(tree)}


_SCOPES = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _builder_keys(tree: ast.AST, p: Path) -> dict[int, str]:
    """D33: id(call) -> "<file>:<line>" of the builder each `g.method(...)` call is made on.

    The builder is the latest `g = StateGraph(...)` at or before the call in the innermost scope
    that assigns `g` (closures included). A call whose `g` is a parameter of an enclosing function
    (a builder passed in), or that no assignment reaches, gets no key and stays in the file's graph.
    """
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def scope_of(node: ast.AST) -> ast.AST | None:
        node = parents.get(node)
        while node is not None and not isinstance(node, _SCOPES):
            node = parents.get(node)
        return node

    sites: dict[tuple[int, str], list[tuple[int, str]]] = defaultdict(list)  # -> (line, key)
    assignments = _builder_assignments(tree)
    per_line = Counter(a.lineno for a, _ in assignments)  # type: ignore[attr-defined]
    for assignment, var in assignments:
        sites[(id(scope_of(assignment)), var)].append(
            (assignment.lineno, _builder_key(assignment, p, per_line))
        )

    keys: dict[int, str] = {}
    for call in ast.walk(tree):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)):
            continue
        var = call.func.value.id
        scope = scope_of(call)
        while scope is not None:
            if var in _parameters(scope):
                break
            lines = sites.get((id(scope), var))
            if lines:
                before = [site for site in lines if site[0] <= call.lineno]
                if before:
                    keys[id(call)] = max(before)[1]
                break
            scope = scope_of(scope)
    return keys


def _builder_key(assignment: ast.AST, p: Path, per_line: Counter) -> str:
    """`<file>:<line>` of a builder assignment; `<line>.<col>` when another builder is assigned on
    the same line (`a = StateGraph(S); b = StateGraph(S)`), so the two stay apart. The usual
    one-per-line key is unchanged, and the part after the last colon is still the position.
    `per_line` counts the file's builder assignments by line."""
    line, col = assignment.lineno, assignment.col_offset  # type: ignore[attr-defined]
    return f"{p}:{line}.{col}" if per_line[line] > 1 else f"{p}:{line}"


def _parameters(scope: ast.AST) -> set[str]:
    if isinstance(scope, ast.Module):
        return set()
    a = scope.args  # type: ignore[attr-defined]
    names = [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]
    return {n.arg for n in names if n is not None}


def _is_compile_call(expr: ast.expr | None) -> bool:
    return (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
            and expr.func.attr == "compile")


# --------------------------------------------------------------------------- compiled graphs (D34)

# Methods that run a compiled graph; a node body calling one on a compiled graph delegates to it.
_INVOKE_METHODS = frozenset({"invoke", "ainvoke", "stream", "astream", "batch", "abatch"})
_MAX_IMPORT_HOPS = 5  # re-export chain, as in extraction.project


@dataclass
class _CompiledSites:
    """One module's `x = <builder>.compile(...)` assignments, by (id(scope), x) -> [(line, key)],
    where key is the compiled builder's key (None: the builder is not traced, e.g. a parameter)."""

    tree: ast.Module
    parents: dict[ast.AST, ast.AST]
    keys: dict[int, str]  # _builder_keys of the module
    sites: dict[tuple[int, str], list[tuple[int, str | None]]]
    names: set[str]  # every name assigned a `.compile()` anywhere (the 6a "looks compiled" test)


class _CompiledGraphs:
    """D34: the builder key of the compiled graph an expression names.

    `b.compile()` inline, a variable assigned one (the latest assignment before the use in the
    innermost scope that assigns it; any enclosing scope's latest one, since a function body runs
    after its module is loaded), or a name imported from another file of the scan that is such a
    module-level variable. The key is computed with `_builder_keys` on the defining module, so it
    is exactly the key that module's own extraction tags the builder's nodes with.
    """

    def __init__(self, module: PyModule, symbols, keys: dict[int, str]) -> None:
        self._path = module.path
        self._symbols = symbols
        self._project = module.project
        self._keys: dict[Path, dict[int, str]] = {module.path: keys}
        self._cache: dict[Path, _CompiledSites | None] = {
            module.path: _compiled_sites(
                module.tree, keys, lambda call: self._factory(module.path, call)
            ),
        }

    def key_of(self, expr: ast.expr | None, path: Path | None = None) -> tuple[bool, str | None]:
        """(is a compiled graph, its builder key or None when it cannot be determined), for `expr`
        as written in module `path` (default: the module being parsed)."""
        path = path or self._path
        info = self._sites(path)
        if info is None or expr is None:
            return False, None
        if _is_compile_call(expr):
            return True, info.keys.get(id(expr))
        if isinstance(expr, ast.Call):  # `add_node("x", build_graph())`
            return self._factory(path, expr) or (False, None)
        if isinstance(expr, ast.Name):
            found = self._scoped(info, expr)
            if found is not None:
                return found
            found = self._imported(self._symbols_of(path), expr.id, _MAX_IMPORT_HOPS)
            if found is not None:
                return found
            return (expr.id in info.names), None
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            sym = self._symbols_of(path)
            target = self._project.alias_module(sym, expr.value.id) if sym is not None else None
            if target is not None:
                found = self._module_var(target, expr.attr, _MAX_IMPORT_HOPS)
                if found is not None:
                    return found
        return False, None

    def invoked(self, funcdef, funcdefs) -> tuple[list[str], list[str]]:
        """(builder keys, expressions whose key is unknown) of compiled graphs a node body runs
        (`g.invoke(...)` and friends), in the body or a helper it calls (as `_scan_body` does)."""
        keys: set[str] = set()
        unknown: list[str] = []
        visited: set[int] = set()
        worklist = [funcdef]
        while worklist and len(visited) < _MAX_INTERPROC_FUNCS:
            current = worklist.pop()
            if id(current) in visited:
                continue
            visited.add(id(current))
            scope = funcdefs.scope_of(current) if isinstance(funcdefs, Symbols) else None
            path = (scope.path if scope is not None else None) or self._path
            for node in ast.walk(current):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr in _INVOKE_METHODS:
                    if isinstance(func.value, ast.Subscript):
                        compiled, key = self._subscripted(func.value, path)
                    else:
                        compiled, key = self.key_of(func.value, path)
                    if compiled and key is not None:
                        keys.add(key)
                    elif compiled:
                        unknown.append(ast.unparse(func.value)[:80])
                target, _ = _resolve_call(funcdefs, _dotted_name(func), current)
                if target is not None and id(target) not in visited:
                    worklist.append(target)
        return sorted(keys), sorted(set(unknown))

    # ----------------------------------------------------------------- helpers

    def _subscripted(self, expr: ast.Subscript, path: Path) -> tuple[bool, str | None]:
        """`C[k]` run from a node body, as `key_of` answers for a name.

        Compiled only on the same evidence `key_of` asks of a name: the container `C` (a bare
        name) is assigned somewhere in its module a dict / list / tuple literal (or comprehension)
        holding a compiled graph, or has a compiled graph stored into it (`C[k] = b.compile()`);
        else, if `C` is imported, the same holds in the module it comes from. Any other `x[k]`
        (`chains["summarize"].invoke(...)`) is not taken for a graph, as before. The key is known
        only in the exact case: `C` is bound once, at module level, to a dict literal with string
        keys, never stored into, deleted from, rebound (a local binding of the name in a function
        counts) or mutated, and `k` is a literal key of it; the value there is then read as
        `key_of` reads a name's value. Every other compiled container is (True, None): reported,
        never silently skipped."""
        container = expr.value
        info = self._sites(path)
        if not isinstance(container, ast.Name) or info is None:
            return False, None
        scope = _scope_of(info.parents, expr)
        while scope is not None and not isinstance(scope, ast.Module):
            if container.id in _parameters(scope):
                return False, None
            scope = _scope_of(info.parents, scope)
        return self._container(path, container.id, _const_str(expr.slice), _MAX_IMPORT_HOPS)

    def _container(self, path: Path, name: str, item: str | None, hops: int
                   ) -> tuple[bool, str | None]:
        info = self._sites(path)
        if info is None or hops < 0:
            return False, None
        bindings: list[tuple[ast.AST, ast.expr]] = []  # (statement, value) binding `name`
        stored: list[ast.expr] = []  # values stored into it: `name[k] = value`
        # Rebound other than by an assignment (a loop or `with` target, `+=`, `:=`), deleted from,
        # or a method called on it that may change it: its contents are not the literal's.
        touched = False
        rebinds = 0
        for node in ast.walk(info.tree):
            if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Store):
                rebinds += 1
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    if isinstance(t, ast.Name) and t.id == name:
                        bindings.append((node, node.value))
                    elif (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
                            and t.value.id == name):
                        stored.append(node.value)
            elif (isinstance(node, ast.Delete) and _names_in(node.targets, name)) or (
                isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == name
                and node.func.attr not in _READ_METHODS
            ):
                touched = True
        touched = touched or rebinds != len(bindings)
        values = [v for _, v in bindings for v in _held_values(v)] + stored
        if not any(self.key_of(v, path)[0] for v in values):
            sym = self._symbols_of(path)
            target = (self._project.import_target(sym, name)
                      if sym is not None and self._project is not None and not bindings else None)
            if target is None:
                return False, None
            return self._container(target[0], target[1], item, hops - 1)
        module_level = [b for b, _ in bindings if _scope_of(info.parents, b) is info.tree]
        exact = (
            item is not None and not stored and not touched and len(bindings) == 1
            and module_level and isinstance(bindings[0][1], ast.Dict)
        )
        if exact:
            table = bindings[0][1]
            assert isinstance(table, ast.Dict)
            if all(k is not None and _const_str(k) is not None for k in table.keys):
                for k, v in zip(table.keys, table.values, strict=True):
                    if _const_str(k) == item:  # type: ignore[arg-type]
                        compiled, key = self.key_of(v, path)
                        return (True, key) if compiled else (False, None)
                return True, None  # not one of its keys: a KeyError, or a key added elsewhere
        return True, None

    def _sites(self, path: Path) -> _CompiledSites | None:
        if path not in self._cache:
            self._cache[path] = None  # a cycle of factory modules resolves to nothing
            tree = self._tree(path)
            if tree is not None:
                self._cache[path] = _compiled_sites(
                    tree, self._keys_of(path, tree), lambda call: self._factory(path, call)
                )
        return self._cache[path]

    def _tree(self, path: Path) -> ast.Module | None:
        try:
            return self._project.module(path).tree if self._project is not None else None
        except (ValueError, OSError):
            return None

    def _keys_of(self, path: Path, tree: ast.Module) -> dict[int, str]:
        if path not in self._keys:
            self._keys[path] = _builder_keys(tree, path)
        return self._keys[path]

    def _factory(self, path: Path, call: ast.Call) -> tuple[bool, str | None] | None:
        """`f(...)` where `f` (in this module or an imported scanned one) returns a compiled graph:
        (True, key) if every `return` in `f` is `<builder>.compile(...)` on one traced builder;
        (True, None) if some return is a compile but the key is not certain; None otherwise."""
        name = _dotted_name(call.func)
        sym = self._symbols_of(path)
        if name is None or sym is None or _is_compile_call(call):
            return None
        funcdef = sym.get(name)
        if not isinstance(funcdef, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return None
        returns = [n.value for n in _own_walk(funcdef.body) if isinstance(n, ast.Return)]
        compiled = [r for r in returns if _is_compile_call(r)]
        if not compiled:
            return None
        owner = sym.scope_of(funcdef).path or path
        tree = self._tree(owner) if owner != self._path else None
        keys = self._keys.get(owner) if tree is None else self._keys_of(owner, tree)
        found = {(keys or {}).get(id(r)) for r in compiled}
        if len(compiled) == len(returns) and len(found) == 1 and None not in found:
            return True, found.pop()
        return True, None

    def _symbols_of(self, path: Path):
        if path == self._path:
            return self._symbols if isinstance(self._symbols, Symbols) else None
        return self._project.symbols(path) if self._project is not None else None

    def _scoped(self, info: _CompiledSites, ref: ast.Name) -> tuple[bool, str | None] | None:
        own = True
        scope = _scope_of(info.parents, ref)
        while scope is not None:
            if ref.id in _parameters(scope):
                return None
            lines = info.sites.get((id(scope), ref.id))
            if lines:
                before = [s for s in lines if s[0] <= ref.lineno] if own else []
                return True, max(before or lines)[1]
            own = False
            scope = _scope_of(info.parents, scope)
        return None

    def _module_var(self, path: Path, name: str, hops: int) -> tuple[bool, str | None] | None:
        info = self._sites(path)
        if info is None:
            return None
        lines = info.sites.get((id(info.tree), name))
        if lines:
            return True, max(lines)[1]
        return self._imported(self._symbols_of(path), name, hops - 1)

    def _imported(self, sym, name: str, hops: int) -> tuple[bool, str | None] | None:
        if sym is None or self._project is None or hops < 0:
            return None
        target = self._project.import_target(sym, name)
        if target is None:
            return None
        return self._module_var(target[0], target[1], hops)


# Methods that read a dict or list without changing it.
_READ_METHODS = frozenset({"get", "items", "keys", "values", "copy", "index", "count"})


def _names_in(exprs: list[ast.expr], name: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == name for e in exprs for n in ast.walk(e))


def _held_values(expr: ast.expr) -> list[ast.expr]:
    """The values a container literal holds: a dict's values, a list / tuple / set's elements,
    a comprehension's element (or value)."""
    if isinstance(expr, ast.Dict):
        return list(expr.values)
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return [e.value if isinstance(e, ast.Starred) else e for e in expr.elts]
    if isinstance(expr, ast.DictComp):
        return [expr.value]
    if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        return [expr.elt]
    return []


def _compiled_sites(tree: ast.Module, keys: dict[int, str], factory) -> _CompiledSites:
    """`factory(call)`: what `x = f(...)` binds, when `f` returns a compiled graph (or None)."""
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    sites: dict[tuple[int, str], list[tuple[int, str | None]]] = defaultdict(list)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if _is_compile_call(value):
            found: tuple[bool, str | None] | None = (True, keys.get(id(value)))
        elif isinstance(value, ast.Call):
            found = factory(value)
        else:
            found = None
        if found is not None:
            scope = _scope_of(parents, node)
            for t in targets:
                if isinstance(t, ast.Name):
                    sites[(id(scope), t.id)].append((node.lineno, found[1]))
    return _CompiledSites(
        tree=tree, parents=parents, keys=keys, sites=dict(sites),
        names={var for _, var in sites},
    )


def _scope_of(parents: dict[ast.AST, ast.AST], node: ast.AST) -> ast.AST | None:
    node = parents.get(node)
    while node is not None and not isinstance(node, _SCOPES):
        node = parents.get(node)
    return node


def _find_factory_vars(tree: ast.AST) -> dict[str, ast.Call]:
    """Names bound to a create_react_agent/create_agent call (e.g. `agent = create_agent(...)`)."""
    out: dict[str, ast.Call] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if isinstance(value, ast.Call) and _last_name(value.func) in _AGENT_FACTORIES:
            for target in targets:
                if isinstance(target, ast.Name):
                    out.setdefault(target.id, value)
    return out


def _is_builder_call(node: ast.AST, builder_vars: set[str]) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in builder_vars
    )


# --------------------------------------------------------------------------- add_node


def _handle_add_node(
    call: ast.Call,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    lists: ListIndex,
    locals_: _LocalValues,
    consumed_factory_vars: set[str],
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
) -> tuple[str, ast.Call] | None:
    """Add one graph node. Returns (node name, the create_*agent call) when the node is a prebuilt
    agent.

    A node whose action cannot be resolved to a body still becomes a node (edges name it), but is
    reported as `unresolved_node_action` (D32): an empty node would otherwise hide every path
    through it.
    """
    factory_vars = locals_.factories
    args = call.args
    if len(args) == 1 and _const_str(args[0]) is not None and _kwarg(call, "action") is not None:
        # add_node("x", action=fn): the keyword form of the two-argument call.
        args = [args[0], _kwarg(call, "action")]
    if len(args) >= 2:
        # add_node(name, action): the name must be a string literal. A non-literal first arg is an
        # explicit-but-dynamic name and must NOT silently fall back to the action's function name.
        name = _const_str(args[0])
        action: ast.expr | None = args[1]
    elif len(args) == 1:
        # add_node(fn): the node name defaults to the function's name.
        action = args[0]
        name = action.id if isinstance(action, ast.Name) else None
    else:
        name, action = None, None

    if name is None:
        result.unresolved.append(_unresolved("dynamic_node_name", call, p))
        return None
    action = _unwrap_action(action, locals_.names)

    # A ToolNode variable (`tool_node = ToolNode([...])`) is read as the ToolNode call it holds.
    if (isinstance(action, ast.Name) and action.id in locals_.tool_nodes
            and _definition(funcdefs, action.id) is None):
        action = locals_.tool_nodes.at(action)

    # ToolNode([...]) registered directly as the action.
    if isinstance(action, ast.Call) and _name_match(action.func, locals_.names) == "ToolNode":
        _add_agent_node(result, node_ids, name, p, call.lineno)
        _link_tools(name, action, funcdefs, result, node_ids, p, call.lineno, lists)
        return None

    # create_react_agent(...)/create_agent(...) as the action.
    if isinstance(action, ast.Call) and _last_name(action.func) in _AGENT_FACTORIES:
        _add_agent_node(result, node_ids, name, p, call.lineno)
        tools_expr = locals_.handoffs.split(name, _factory_tools_expr(action), lists, result, p,
                                            call.lineno)
        _link_tools(name, tools_expr, funcdefs, result, node_ids, p, call.lineno, lists)
        return name, action

    # add_node("x", agent) where `agent = create_react_agent(...)` was assigned earlier.
    if isinstance(action, ast.Name) and action.id in factory_vars:
        consumed_factory_vars.add(action.id)
        _add_agent_node(result, node_ids, name, p, call.lineno)
        tools_expr = locals_.handoffs.split(
            name, _factory_tools_expr(factory_vars[action.id]), lists, result, p, call.lineno
        )
        _link_tools(name, tools_expr, funcdefs, result, node_ids, p, call.lineno, lists)
        return name, factory_vars[action.id]

    # Plain function action: record its calls + boundary signals, and follow any bind_tools.
    funcdef = (_action_definition(funcdefs, action, result.unresolved, str(p), call.lineno)
               if _action_funcname(action) else None)
    if isinstance(action, ast.Lambda):  # `add_node("x", lambda state: ...)`: its body is right here
        funcdef = _lambda_def(action, name)
    elif isinstance(action, ast.Call) and locals_.subgraphs.key_of(action)[0]:
        funcdef = None  # `build_graph()` returning a compiled graph: the graph is the action
    detected, has_rejection, has_allowlist = _scan_body(
        funcdef, funcdefs, gaps=result.unresolved, file=str(p)
    )
    node = Node(
        id=name,
        kind=NodeKind.AGENT,
        name=name,
        provenance=Provenance(origin="langgraph", file=str(p), line=call.lineno),
        detected_calls=detected,
        has_rejection=has_rejection,
        has_allowlist_check=has_allowlist,
    )
    if funcdef is not None:
        # D34: compiled graphs the body runs; the pipeline inlines each as a delegate of the node.
        node.invokes_subgraphs, unknown = locals_.subgraphs.invoked(funcdef, funcdefs)
        for expr in unknown:
            result.unresolved.append(Unresolved(
                kind="unresolved_node_action",
                detail=f"{name}: invokes compiled subgraph {expr}",
                file=str(p),
                line=call.lineno,
            ))
        compiled, key = False, None
    else:
        compiled, key = locals_.subgraphs.key_of(action)
        node.subgraph = key  # D34: the pipeline inlines that graph in place of this node
    _add_node(result, node_ids, node)
    if funcdef is not None:
        _link_bound_tools(funcdef, name, funcdefs, lists, result, node_ids, p)
        _link_control_handoffs(funcdef, name, result, p)
    elif key is None:
        what = "compiled subgraph " if compiled else ""
        result.unresolved.append(Unresolved(
            kind="unresolved_node_action",
            detail=f"{name}: {what}{ast.unparse(action)[:80] if action is not None else '?'}",
            file=str(p),
            line=call.lineno,
        ))
    return None


def _lambda_def(action: ast.Lambda, name: str) -> ast.FunctionDef:
    """A lambda as the function `def <name>(<args>): return <body>`, so it is scanned like one."""
    body = ast.Return(value=action.body, lineno=action.lineno, col_offset=action.col_offset)
    funcdef = ast.FunctionDef(name=name, args=action.args, body=[body], decorator_list=[],
                              returns=None)
    funcdef.lineno, funcdef.col_offset = action.lineno, action.col_offset
    return funcdef


# Wrappers whose first argument is the function that runs as the node (D32).
_ACTION_WRAPPERS = frozenset({"partial", "RunnableCallable", "RunnableLambda"})
_FRAMEWORK_CALLABLES = _ACTION_WRAPPERS | {
    "ToolNode", "HumanInTheLoopMiddleware", "InterruptOnConfig",
}


def _unwrap_action(action: ast.expr | None, names=_ACTION_WRAPPERS) -> ast.expr | None:
    """`partial(fn, ...)` / `RunnableCallable(fn, afn)` / `RunnableLambda(fn)` -> `fn` (the first
    argument that is not None: `RunnableCallable(None, afn)` runs `afn`)."""
    while isinstance(action, ast.Call) and _name_match(action.func, names) in _ACTION_WRAPPERS:
        candidates = [
            a for a in [*action.args, *(k.value for k in action.keywords if k.arg == "func")]
            if not (isinstance(a, ast.Constant) and a.value is None)
        ]
        if not candidates:
            return action
        action = candidates[0]
    return action


def _handle_factory_agent(
    name: str,
    factory_call: ast.Call,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    lists: ListIndex,
    locals_: _LocalValues,
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
) -> None:
    """Model a standalone `agent = create_react_agent(model, tools)` as AGENT node + TOOL nodes."""
    _add_agent_node(result, node_ids, name, p, factory_call.lineno)
    tools_expr = locals_.handoffs.split(
        name, _factory_tools_expr(factory_call), lists, result, p, factory_call.lineno
    )
    _link_tools(name, tools_expr, funcdefs, result, node_ids, p, factory_call.lineno, lists)


def _add_agent_node(
    result: ExtractionResult, node_ids: set[str], name: str, p: Path, line: int
) -> None:
    _add_node(
        result,
        node_ids,
        Node(
            id=name,
            kind=NodeKind.AGENT,
            name=name,
            provenance=Provenance(origin="langgraph", file=str(p), line=line),
        ),
    )


# --------------------------------------------------------------------------- swarm handoffs (D40)

_SWARM_PACKAGE = "langgraph_swarm"
_SUPERVISOR_PACKAGE = "langgraph_supervisor"
_HANDOFF_FACTORY = "create_handoff_tool"
_SUPERVISOR_FACTORY = "create_supervisor"
# langgraph-supervisor functions not modeled: each call is an `unmodeled_framework` gap.
_SUPERVISOR_FUNCTIONS = frozenset({
    _SUPERVISOR_FACTORY, _HANDOFF_FACTORY, "create_forward_message_tool",
})


class _PackageCalls:
    """Which calls of a file call one of `functions` of the external `package`: imported by
    name, with an alias, or reached through a module import (`import pkg as p; p.f(...)`,
    `from pkg import mod; mod.f(...)`). A project's own function of the same name does not count.
    """

    def __init__(self, tree: ast.Module, package: str, functions: frozenset[str]) -> None:
        def in_package(module: str) -> bool:
            return module == package or module.startswith(f"{package}.")

        imports, aliases = _imports_of(tree)
        from_package = {local: original for local, (module, level, original, _) in imports.items()
                        if level == 0 and in_package(module)}
        self._functions = functions
        # Local name -> the function it is; other names imported from the package may be modules.
        self._direct = {local: original for local, original in from_package.items()
                        if original in functions}
        self._modules = {local for local, original in from_package.items()
                         if original not in functions}
        self._modules |= {local for local, (module, _, _) in aliases.items()
                          if in_package(module)}

    def __bool__(self) -> bool:
        return bool(self._direct or self._modules)

    def function(self, expr: ast.expr) -> str | None:
        """The package function `expr` calls, or None."""
        if not isinstance(expr, ast.Call):
            return None
        if isinstance(expr.func, ast.Name):
            return self._direct.get(expr.func.id)
        dotted = _dotted_name(expr.func)
        if dotted is None or "." not in dotted:
            return None
        root, *_, last = dotted.split(".")
        return last if last in self._functions and root in self._modules else None


def _supervisor_gaps(calls: _PackageCalls, tree: ast.Module, p: Path) -> list[Unresolved]:
    """langgraph-supervisor is not modeled (roadmap Phase 8b): report it instead of passing over
    it. `create_supervisor(agents, ...)` routes between workers through handoff tools of its own,
    so the workers' paths into each other are not seen; one `unmodeled_framework` gap at the call.
    Its `create_handoff_tool` / `create_forward_message_tool` elsewhere (in an agent's tools) is
    one gap each; inside a `create_supervisor(...)` call it is covered by that call's gap."""
    if not calls:
        return []
    gaps: list[Unresolved] = []
    covered: set[int] = set()
    for node in ast.walk(tree):
        if calls.function(node) != _SUPERVISOR_FACTORY:
            continue
        assert isinstance(node, ast.Call)
        covered |= {id(n) for n in ast.walk(node) if n is not node}
        agents = node.args[0] if node.args else _kwarg(node, "agents")
        shown = ast.unparse(agents)[:120] if agents is not None else "?"
        gaps.append(Unresolved(
            kind="unmodeled_framework",
            detail=f"langgraph_supervisor.create_supervisor: supervisor routing to {shown} is "
                   f"not modeled",
            file=str(p), line=node.lineno,
        ))
    for node in ast.walk(tree):
        function = calls.function(node)
        if function is None or function == _SUPERVISOR_FACTORY or id(node) in covered:
            continue
        gaps.append(Unresolved(
            kind="unmodeled_framework",
            detail=f"langgraph_supervisor.{function}: {ast.unparse(node)[:120]} is not modeled",
            file=str(p), line=node.lineno,  # type: ignore[attr-defined]
        ))
    return sorted(gaps, key=lambda g: (g.line or 0, g.detail))


class _SwarmHandoffs:
    """D40: langgraph-swarm `create_handoff_tool(agent_name="x")` in an agent's tools is a handoff
    from that agent to agent `x`, not a tool.

    At run time the tool returns `Command(goto="x", graph=Command.PARENT)`: control passes to the
    swarm's node `x`, which `create_swarm` names after each agent's `name=`. Read as a tool, every
    agent was joined to every other through one shared node (`create_handoff_tool`), no swarm loop
    was a cycle, and the keyword `create` made that node a FILE_WRITE sink. So each call becomes a
    CALL edge owner -> x, the edge OpenAI Agents handoffs use, and no TOOL node.

    Only the factory imported from `langgraph_swarm` (by name, an alias, or through a module
    import) is read this way: a project's own `create_handoff_tool` is an ordinary tool, as before.
    The target is matched to an agent after every agent of the file is known (`resolve`).
    """

    def __init__(self, tree: ast.Module, supervisor: _PackageCalls,
                 names=frozenset({"ToolNode"})) -> None:
        self._names = names
        self._swarm = _PackageCalls(tree, _SWARM_PACKAGE, frozenset({_HANDOFF_FACTORY}))
        # langgraph-supervisor tools are not modeled: dropped from the tools here (no TOOL node),
        # and reported by `_supervisor_gaps`.
        self._supervisor = supervisor
        self._pending: list[tuple[Edge, str]] = []  # (edge to a name, the agent name it names)
        # `transfer = create_handoff_tool(...)`, then `tools=[transfer]`: the variable is the call.
        # Only a name assigned exactly once in the file; a rebound one is read as a plain tool.
        assigned: dict[str, list[ast.expr]] = defaultdict(list)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(
                    node.targets[0], ast.Name):
                assigned[node.targets[0].id].append(node.value)
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)) and isinstance(
                    node.target, ast.Name):
                assigned[node.target.id].append(getattr(node, "value", None) or node.target)
        self._vars = {name: values[0] for name, values in assigned.items()
                      if len(values) == 1 and self._swarm.function(values[0]) is not None}

    def _call(self, expr: ast.expr) -> ast.expr:
        """The handoff call a variable holds, else `expr` itself."""
        return self._vars.get(expr.id, expr) if isinstance(expr, ast.Name) else expr

    def is_handoff(self, expr: ast.expr) -> bool:
        return self._swarm.function(self._call(expr)) is not None

    def _removed(self, expr: ast.expr) -> bool:
        return self.is_handoff(expr) or self._supervisor.function(expr) is not None

    def split(self, owner: str, tools_expr: ast.expr | None, lists: ListIndex,
              result: ExtractionResult, p: Path, line: int) -> ast.expr | None:
        """The tools expression minus its handoff tools, each recorded as an edge from `owner`,
        and minus langgraph-supervisor tools (reported as gaps, not modeled).

        Returned unchanged when it holds no such tool, so `_link_tools` reads it exactly as
        before. Otherwise the remaining elements are returned as a list literal, and the parts
        that cannot be resolved are reported here, as `_link_tools` would have reported them."""
        if tools_expr is None or not (self._swarm or self._supervisor):
            return tools_expr
        inner = tools_expr
        if isinstance(inner, ast.Call) and _name_match(inner.func, self._names) == "ToolNode":
            if not inner.args:
                return tools_expr
            inner = inner.args[0]
        elements, dynamic = _flatten_tool_exprs(inner, lists)
        handoffs = [self._call(e) for e in elements if self.is_handoff(e)]
        if not any(self._removed(e) for e in elements):
            return tools_expr
        for detail in dynamic:
            result.unresolved.append(
                Unresolved(kind="dynamic_tool_list", detail=detail, file=str(p), line=line)
            )
        for call in handoffs:
            target = _kwarg(call, "agent_name") or (call.args[0] if call.args else None)
            name = _const_str(target) if target is not None else None
            if name is None:
                result.unresolved.append(Unresolved(
                    kind="dynamic_handoff",
                    detail=f"{owner}: {ast.unparse(call)[:120]}",
                    file=str(p),
                    line=call.lineno,
                ))
                continue
            edge = Edge(source=owner, target=name, kind=EdgeKind.CALL, handoff=True)
            result.edges.append(edge)
            self._pending.append((edge, name))
        return ast.List(elts=[e for e in elements if not self._removed(e)], ctx=ast.Load())

    def resolve(self, agents: dict[tuple[str | None, str], ast.Call],
                result: ExtractionResult) -> None:
        """Point each handoff at the agent node whose `name=` it names (`create_swarm` adds each
        agent as a node of that name; our node id is the variable or `add_node` name). Agents of
        the edge's own graph are preferred; several matches are all wired (over-approximating is
        the safe direction). A name no agent has stays as written: an agent node of that id, or
        else an `undeclared_node` gap (D32)."""
        by_name: dict[str, list[tuple[str | None, str]]] = defaultdict(list)
        for (graph, node_id), call in agents.items():
            name = _str_kwarg(call, "name")
            if name is not None:
                by_name[name].append((graph, node_id))
        for edge, name in self._pending:
            matches = by_name.get(name, [])
            own = [m for m in matches if m[0] == edge.graph]
            targets = sorted({node_id for _, node_id in (own or matches)})
            if not targets:
                continue
            edge.target = targets[0]
            result.edges.extend(
                Edge(source=edge.source, target=t, kind=EdgeKind.CALL, graph=edge.graph,
                     handoff=True)
                for t in targets[1:]
            )


# --------------------------------------------------------------------------- bind_tools wiring


def _link_bound_tools(
    funcdef: ast.FunctionDef | ast.AsyncFunctionDef,
    owner_id: str,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    lists: ListIndex,
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
) -> None:
    """Follow `something.bind_tools([...])` calls inside a node body and link the tools."""
    for node in ast.walk(funcdef):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr != "bind_tools":
            continue
        tools_expr = node.args[0] if node.args else None
        if tools_expr is None:
            for kw in node.keywords:
                if kw.arg == "tools":
                    tools_expr = kw.value
        _link_tools(owner_id, tools_expr, funcdefs, result, node_ids, p, node.lineno, lists)


def _factory_tools_expr(call: ast.Call) -> ast.expr | None:
    """The tools argument of a create_react_agent/create_agent call (arg 2 or `tools=`)."""
    if len(call.args) >= 2:
        return call.args[1]
    for kw in call.keywords:
        if kw.arg == "tools":
            return kw.value
    return None


def compile_sites(module: PyModule) -> list[tuple[str, frozenset[str]]]:
    """(builder key, interrupt names) of every `.compile(...)` this module makes of a traced
    builder: its own builders, and builders imported from another scanned file.

    D34's rule (a builder compiled several times pauses only where every compile pauses) holds
    across files: `from graph_def import builder; app = builder.compile()` runs every node of
    `graph_def`'s builder unpaused, whatever `graph_def`'s own compile pauses at, and a pause only
    the importer's compile has is still a pause when the defining file never compiles. The parser
    of the defining file cannot see its importers, so the pipeline gathers these sites from every
    scanned file and combines them (`pipeline._combine_compiles`). An imported builder is a
    module-level `StateGraph(...)` variable of the file the import resolves to (re-exports
    followed); its key is the latest module-level assignment, the binding an importer sees.
    """
    tree, p = module.tree, module.path
    builder_vars = _find_builder_vars(tree)
    keys = _builder_keys(tree, p)
    project = module.project
    sym = project.symbols(p) if project is not None else None
    # A name the call's own scopes rebind (or take as a parameter) may not be the import; another
    # function's local of the same name says nothing about it.
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    stored: dict[int, set[str]] = defaultdict(set)  # id(scope) -> names it binds
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            stored[id(_scope_of(parents, n))].add(n.id)
        elif isinstance(n, ast.arg):
            stored[id(_scope_of(parents, n))].add(n.arg)

    def shadowed(call: ast.AST, name: str) -> bool:
        scope = _scope_of(parents, call)
        while scope is not None:
            if name in stored[id(scope)]:
                return True
            scope = _scope_of(parents, scope)
        return False
    out: list[tuple[str, frozenset[str]]] = []
    for call in ast.walk(tree):
        if not (_is_compile_call(call) and isinstance(call, ast.Call)):
            continue
        receiver = call.func.value  # type: ignore[union-attr]
        key = keys.get(id(call)) if _is_builder_call(call, builder_vars) else None
        if key is None and sym is not None:
            if isinstance(receiver, ast.Name) and not shadowed(call, receiver.id):
                target = project.import_target(sym, receiver.id)
                key = _imported_builder_key(project, *target) if target else None
            elif (isinstance(receiver, ast.Attribute) and isinstance(receiver.value, ast.Name)
                    and not shadowed(call, receiver.value.id)):
                path = project.alias_module(sym, receiver.value.id)
                key = _imported_builder_key(project, path, receiver.attr) if path else None
        if key is not None:
            out.append((key, frozenset(_compile_interrupt_nodes(call))))
    return sorted(out, key=lambda site: (site[0], sorted(site[1])))


def _imported_builder_key(project, path: Path, name: str, hops: int = _MAX_IMPORT_HOPS
                          ) -> str | None:
    """The key of module `path`'s module-level builder variable `name`, following re-exports."""
    try:
        target = project.module(path)
    except (ValueError, OSError):
        return None
    parents = {child: node for node in ast.walk(target.tree)
               for child in ast.iter_child_nodes(node)}
    assignments = _builder_assignments(target.tree)
    per_line = Counter(a.lineno for a, _ in assignments)  # type: ignore[attr-defined]
    sites = [(assignment.lineno, _builder_key(assignment, target.path, per_line))
             for assignment, var in assignments
             if var == name and _scope_of(parents, assignment) is target.tree]
    if sites:
        return max(sites)[1]
    sym = project.symbols(target.path)
    following = project.import_target(sym, name) if sym is not None and hops > 0 else None
    return _imported_builder_key(project, *following, hops - 1) if following else None


def _paused_everywhere(sites: list[set[str]]) -> set[str]:
    """The node names every compile site pauses at. `"*"` (every node) matches any name; one site
    alone keeps its literal names, as before, so `"*"` never makes a new boundary."""
    explicit = [names for names in sites if _ALL not in names]
    return set.intersection(*explicit) if explicit else set.intersection(*sites)


def _compile_interrupt_nodes(call: ast.Call) -> set[str]:
    """Literal node names from compile(interrupt_before=[...], interrupt_after=[...])."""
    names: set[str] = set()
    for kw in call.keywords:
        if kw.arg in ("interrupt_before", "interrupt_after") and isinstance(
            kw.value, (ast.List, ast.Tuple)
        ):
            for element in kw.value.elts:
                literal = _const_str(element)
                if literal is not None:
                    names.add(literal)
    return names


# --------------------------------------------------------------------------- edges


def _handle_add_edge(call: ast.Call, result: ExtractionResult, p: Path) -> None:
    if len(call.args) < 2:
        result.unresolved.append(_unresolved("malformed_add_edge", call, p))
        return
    first = call.args[0]
    # `add_edge(["a", "b"], "c")` is a join edge: c runs after a and b. Each start is an edge.
    starts = first.elts if isinstance(first, (ast.List, ast.Tuple)) else [first]
    sources = [name for s in starts for name in _endpoints(s)]
    targets = _endpoints(call.args[1])
    if not starts or None in sources or None in targets:
        result.unresolved.append(_unresolved("dynamic_edge", call, p))
    for source in sources:
        for target in targets:
            if source is not None and target is not None:
                result.edges.append(Edge(source=source, target=target, kind=EdgeKind.CALL))


def _endpoints(expr: ast.expr) -> list[str | None]:
    """Possible node names for an edge endpoint; `None` marks a part that cannot be resolved.

    `"a" if cond else "b"` can only be one of its branches, so both are edges (over-approximating
    reachability is the safe direction). A list is not a valid target, so it stays unresolved.
    """
    if isinstance(expr, ast.IfExp):
        return [*_endpoints(expr.body), *_endpoints(expr.orelse)]
    return [_edge_endpoint(expr)]


def _handle_conditional_edges(call: ast.Call, result: ExtractionResult, p: Path) -> None:
    if not call.args:
        result.unresolved.append(_unresolved("malformed_conditional_edges", call, p))
        return
    source = _edge_endpoint(call.args[0])
    if source is None:
        result.unresolved.append(_unresolved("dynamic_conditional_source", call, p))
        return

    path_map = call.args[2] if len(call.args) >= 3 else None
    for kw in call.keywords:
        if kw.arg == "path_map":
            path_map = kw.value

    # The path map's targets: a dict's values, or (the router returns node names) a list or tuple
    # of node names. A starred or computed element is one unknown target, as a computed dict value.
    if isinstance(path_map, ast.Dict):
        values = list(path_map.values)
    elif isinstance(path_map, (ast.List, ast.Tuple)):
        values = list(path_map.elts)
    else:
        # Without a literal path map we cannot know the routing targets — flag, don't guess.
        result.unresolved.append(_unresolved("dynamic_conditional_edges", call, p))
        return

    for value in values:
        target = _edge_endpoint(value)
        if target is None:
            result.unresolved.append(_unresolved("dynamic_conditional_target", call, p))
            continue
        result.edges.append(Edge(source=source, target=target, kind=EdgeKind.CALL))


# --------------------------------------------------------------------------- tool approvals


def _apply_tool_approvals(
    agent_factories: dict[tuple[str | None, str], ast.Call], result: ExtractionResult, p: Path,
    names=_FRAMEWORK_CALLABLES,
) -> None:
    """D19/D22: a tool is a human-in-the-loop point if every agent in its graph that uses it is a
    prebuilt agent that approves it (`interrupt_on`, or `interrupt_before=["tools"]`). Agents and
    tools are keyed by (graph, id): one file may build several graphs (D33)."""
    approvals = {
        agent: _factory_approvals(call, result, p, names)
        for agent, call in agent_factories.items()
    }
    delegating: dict[tuple[str | None, str], set[tuple[str | None, str]]] = {}
    for edge in result.edges:
        if edge.kind is EdgeKind.DELEGATION:
            delegating.setdefault((edge.graph, edge.target), set()).add((edge.graph, edge.source))
    for node in result.nodes:
        agents = delegating.get((node.graph, node.id))
        if node.kind is NodeKind.TOOL and agents and all(
            agent in approvals and (_ALL in approvals[agent] or node.id in approvals[agent])
            for agent in agents
        ):
            node.is_interrupt_point = True


_ALL = "*"


def _factory_approvals(call: ast.Call, result: ExtractionResult, p: Path,
                       framework=_FRAMEWORK_CALLABLES) -> set[str]:
    approved: set[str] = set()
    for key in ("interrupt_before", "interrupt_after"):
        value = _kwarg(call, key)
        names = value.elts if isinstance(value, (ast.List, ast.Tuple)) else [value]
        if value is not None and any(_const_str(n) in ("tools", _ALL) for n in names):
            approved.add(_ALL)
    middleware = _kwarg(call, "middleware")
    if not isinstance(middleware, (ast.List, ast.Tuple)):
        return approved
    for element in middleware.elts:
        if not (isinstance(element, ast.Call)
                and _name_match(element.func, framework) == "HumanInTheLoopMiddleware"):
            continue
        table = _kwarg(element, "interrupt_on") or (element.args[0] if element.args else None)
        if not isinstance(table, ast.Dict) or None in table.keys:
            detail = "interrupt_on is not a literal"
            result.unresolved.append(_unresolved_detail("conditional_approval", element, p, detail))
            continue
        for key, setting in zip(table.keys, table.values, strict=True):
            tool_name = _const_str(key)
            verdict = _approval(setting, framework)
            if tool_name is not None and verdict is True:
                approved.add(tool_name)
            elif verdict is None:
                result.unresolved.append(_unresolved_detail(
                    "conditional_approval", setting, p, f"{tool_name}: approval not a literal"
                ))
    return approved


def _approval(setting: ast.expr, names=_FRAMEWORK_CALLABLES) -> bool | None:
    """True (always asks), False (never), None (not statically known)."""
    if isinstance(setting, ast.Constant) and isinstance(setting.value, bool):
        return setting.value
    if isinstance(setting, ast.Dict):
        return None if None in setting.keys else True  # `**spread` hides what it sets
    if isinstance(setting, ast.Call) and (
        _name_match(setting.func, names) == "InterruptOnConfig"
        or (isinstance(setting.func, ast.Name) and setting.func.id == "dict")
    ):
        return None if any(k.arg is None for k in setting.keywords) else True
    return None


def _unresolved_detail(kind: str, node: ast.AST, p: Path, detail: str) -> Unresolved:
    return Unresolved(kind=kind, detail=detail, file=str(p), line=getattr(node, "lineno", None))
