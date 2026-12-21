"""Shared AST-scanning and graph-building helpers for the Python-source extractors.

These are framework-agnostic building blocks used by every `.py` parser (langgraph, openai_agents,
crewai, fastmcp): resolving names, scanning a function body interprocedurally, adding IR nodes,
linking a tool list to DELEGATION edges, and following Command/Send control-flow handoffs. The
agent parsers also share agent-variable discovery (`_find_agent_bindings`, which fills
`ExtractionResult.agents`) and the D35 test of whether an agent position names an import
(`_agent_target`: recorded as an AgentRef, resolved across files by the pipeline, never here;
a star import counts, see `_imported_name`). One exception to "never cross-file here": a tool
wrapper bound in another scanned file (`diag = FunctionTool(fn)`) is followed to that file by
`_link_imported_wrappers`, as the tool resolver already follows an imported function. Keeping
them here means no parser imports internals from another parser — `langgraph` is a parser, not
the shared helper library it had grown into.

Names keep the leading underscore: they are package-internal to `extraction`, imported by the
sibling parser modules but not part of the public API.
"""

from __future__ import annotations

import ast
import builtins
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from agent_boundary_scan.ir import (
    END_ID,
    START_ID,
    AgentRef,
    CallEvidence,
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
    Unresolved,
)

# Upper bound on the transitive local-call closure scanned per node (pathological-input guard).
_MAX_INTERPROC_FUNCS = 100
_START_END = {"START": START_ID, "END": END_ID}

# Calls that neutralize taint for injection purposes. Deliberately short — under-sanitizing errs
# toward flagging (a false positive), which is the safe direction versus missing a real injection.
_SANITIZER_DOTTED = frozenset({"shlex.quote", "urllib.parse.quote", "html.escape"})
_SANITIZER_BARE = frozenset({"int", "float", "bool"})


# --------------------------------------------------------------------------- parsed modules


@dataclass(frozen=True)
class PyModule:
    """A Python source file read and parsed once, shared by every framework parser.

    `project` (a ProjectIndex) is set when the file is part of a scan, so imports can be resolved
    against the other files of that scan; it is None for a standalone parse.
    """

    path: Path
    tree: ast.Module
    project: object | None = field(default=None, compare=False)


def load_module(path: str | Path) -> PyModule:
    """Read and parse a `.py` file; raise ValueError naming the file if it is not valid Python."""
    p = Path(path)
    src = p.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, filename=str(p))
    except SyntaxError as exc:
        raise ValueError(f"{p}: could not parse Python source: {exc}") from exc
    return PyModule(path=p, tree=tree)


def _as_module(source: str | Path | PyModule) -> PyModule:
    return source if isinstance(source, PyModule) else load_module(source)


# --------------------------------------------------------------------------- ast utilities


def _dotted_name(expr: ast.expr) -> str | None:
    """Best-effort dotted name of a call target: Name -> "f", Attribute -> "a.b.c"."""
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        base = _dotted_name(expr.value)
        return f"{base}.{expr.attr}" if base else expr.attr
    return None


def _last_name(expr: ast.expr) -> str | None:
    """The final component of a dotted call target: `pkg.mod.ToolNode` -> "ToolNode"."""
    dotted = _dotted_name(expr)
    return dotted.split(".")[-1] if dotted else None


def _const_str(expr: ast.expr) -> str | None:
    return expr.value if isinstance(expr, ast.Constant) and isinstance(expr.value, str) else None


def _edge_endpoint(expr: ast.expr) -> str | None:
    """A string literal node name, or the START/END sentinels."""
    literal = _const_str(expr)
    if literal is not None:
        return literal
    if isinstance(expr, ast.Name) and expr.id in _START_END:
        return _START_END[expr.id]
    if isinstance(expr, ast.Attribute) and expr.attr in _START_END:
        return _START_END[expr.attr]
    return None


def _action_funcname(expr: ast.expr | None) -> str | None:
    """Resolve a node/tool expression to a name: a Name, an Attribute's attr, or a Call's callee.

    A Call covers inline tool instantiation like `TavilySearch()` -> "TavilySearch".
    """
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    if isinstance(expr, ast.Call):
        return _last_name(expr.func)
    return None


_TOOL_BASES = frozenset({"BaseTool", "StructuredTool"})
_TOOL_METHODS = ("_run", "_arun")  # LangChain / CrewAI entry points, sync preferred


_FuncDef = ast.FunctionDef | ast.AsyncFunctionDef


class Symbols(dict):
    """Function name -> def for bare-name calls, plus each class's method table for `self.` calls.

    A dict subclass so every existing `funcdefs.get(name)` keeps working; `resolve` is the one place
    that decides what a call inside a function body refers to.

    D39: the flat table is file-wide ("first definition wins") and only serves a caller that has
    no use site. A lookup with a use site (`resolve`, `lookup_at`) follows Python's scoping: the
    use site's enclosing functions, innermost first, then the module, then imports. A def nested
    in a function that does not enclose the use site is never used, and a class's methods are
    not bare names outside its body.
    """

    def __init__(self) -> None:
        super().__init__()
        # id(method def) -> {method name -> def} of the class that defines it.
        self.methods: dict[int, dict[str, _FuncDef]] = {}
        # D39 scope index. `enclosing`: id(node) -> the innermost function, class, lambda or module
        # containing it. `scoped`: id(scope) -> name -> defs bound directly in it, `ast.walk`
        # order. `tool_classes` / `classes`: the same for BaseTool classes (keyed to their `_run`)
        # and for every class.
        self.tree: ast.AST | None = None
        self.enclosing: dict[int, ast.AST] = {}
        self.scoped: dict[int, dict[str, list[_FuncDef]]] = {}
        self.tool_classes: dict[int, dict[str, _FuncDef]] = {}
        self.classes: dict[int, dict[str, ast.ClassDef]] = {}
        # Caches for the non-def bindings a scope makes and the defs built from lambdas.
        self._binding_cache: dict[int, dict[str, list[ast.expr | None]]] = {}
        self._lambdas: dict[int, _FuncDef] = {}
        # Set by ProjectIndex for a module that is part of a scan (cross-file resolution).
        self.path: Path | None = None
        self.project = None
        self.imports: dict[str, tuple[str, int, str, int]] = {}
        self.module_aliases: dict[str, tuple[str, int, int]] = {}
        self.bound: set[str] = set()
        self.star_import = False
        # frozenset of canonical names -> their FrameworkNames in this module (see
        # `_module_framework_names`).
        self.framework_cache: dict[frozenset[str], FrameworkNames] = {}
        # (id(node_ids), tool node id) -> (node_ids, the def the tool node was made from): see
        # `_warn_distinct_tool`. Holds node_ids so its id is not reused.
        self.tool_defs: dict[tuple[int, str], tuple[set[str], _FuncDef]] = {}

    def get(self, key, default=None):
        """A local definition, else (in a project) the definition an import of `key` refers to."""
        hit = dict.get(self, key)
        if hit is None and self.project is not None and key:
            hit = self.project.resolve_name(self, key)
        return default if hit is None else hit

    def lookup_definition(self, key: str):
        """Like `get`, for a tool or node definition: a project import that cannot be resolved is
        reported (ambiguous module, or a name the module does not bind), since the body is lost."""
        hit = dict.get(self, key)
        if hit is None and self.project is not None and key:
            hit = self.project.resolve_name(self, key, report=True)
        return hit

    def scope_of(self, funcdef: _FuncDef) -> Symbols:
        """The symbols of the module that defines `funcdef` (calls in its body resolve there)."""
        if self.project is None:
            return self
        return self.project.owner.get(id(funcdef), self)

    def resolve(
        self, qualified: str | None, caller: _FuncDef, gaps: list[Unresolved] | None = None,
        line: int | None = None, file: str | None = None,
    ) -> tuple[_FuncDef | None, bool]:
        """(target def, bound) for a call named `qualified` inside `caller`.

        `bound` is True for `self.m(...)` / `cls.m(...)` to a regular or class method, whose first
        parameter is the instance or class rather than the first argument. A bare name is looked
        up from `caller`'s own body outward (D39); a same-scope duplicate is reported in `gaps`
        at `line`, in the file that defines `caller` (else `file`).
        """
        if qualified is None:
            return None, False
        scope = self.scope_of(caller)
        head, _, attr = qualified.partition(".")
        if head in ("self", "cls") and attr and "." not in attr:
            target = scope.methods.get(id(caller), {}).get(attr)
            if target is not None:
                return target, not _is_staticmethod(target)
            return None, False
        if "." in qualified:
            return scope.get(qualified), False
        chain = scope._chain(caller, inclusive=True)
        if chain is None:
            return scope.get(qualified), False
        found, ambiguous = scope._lookup_in(qualified, chain, report=False)
        if ambiguous and gaps is not None:
            _ambiguity_gap(gaps, qualified, found, scope.path or file, line)
        return found, False

    def lookup_at(self, name: str, site: ast.AST) -> tuple[_FuncDef | None, bool]:
        """(definition, ambiguous) of the bare `name` as Python resolves it at `site` (D39).

        `ambiguous`: the scope that binds it defines it more than once (the first is used). A
        site the index does not know (a node the parser built) falls back to `lookup_definition`.
        """
        chain = self._chain(site, inclusive=False)
        if chain is None:
            return self.lookup_definition(name), False
        return self._lookup_in(name, chain, report=True, shadow=True)

    def _chain(self, site: ast.AST, inclusive: bool) -> list[ast.AST] | None:
        """The scopes a bare name at `site` is looked up in, innermost first, module last.

        `inclusive`: `site` is a function whose own body holds the use. A class body is a scope
        only for code directly in it, as in Python. A node the parser built has no entry; for a
        built function (a lambda read as a def), its first indexed body node stands in.
        """
        if self.tree is None:
            return None
        if inclusive and id(site) in self.enclosing:
            scope: ast.AST | None = site
        elif id(site) in self.enclosing:
            scope = self.enclosing[id(site)]
        else:
            inner = next((n for stmt in getattr(site, "body", []) for n in ast.walk(stmt)
                          if id(n) in self.enclosing), None)
            if inner is None:
                return None
            scope = self.enclosing[id(inner)]
        chain = [scope]
        while scope is not self.tree:
            scope = self.enclosing[id(scope)]
            if not isinstance(scope, ast.ClassDef):
                chain.append(scope)
        return chain

    def _lookup_in(self, name: str, chain: list[ast.AST], report: bool, shadow: bool = False,
                   depth: int = 0):
        """`shadow`: a name a function (or class body) binds other than by a def means that
        binding, never an outer def, as in Python; it resolves only when it is an assignment
        this index can follow (`x = factory(...)`, `x = other`), else to None. Without `shadow`
        (a call followed inside a body, where a miss loses evidence silently) such a binding is
        followed when it can be and skipped otherwise. Module-level bindings never shadow: a name
        there may also be an import, which the project resolves."""
        for scope in chain:
            defs = self.scoped.get(id(scope), {}).get(name)
            if defs:
                return defs[0], len(defs) > 1
            tool = self.tool_classes.get(id(scope), {}).get(name)
            if tool is not None:
                return tool, False
            values = self._bindings(scope).get(name)
            if values:
                found = self._follow_values(values, depth)
                if found is not None or (shadow and scope is not self.tree):
                    return found, False
        if self.project is not None and name:
            return self.project.resolve_name(self, name, report=report, local=False), False
        return None, False

    def module_value(self, name: str) -> _FuncDef | None:
        """The def a module-level assignment of `name` holds (`shell = make_shell()`), for a
        name another module imports; None when it is not one this index can follow."""
        if self.tree is None or "." in name:
            return None
        values = self._bindings(self.tree).get(name)
        return self._follow_values(values, 1) if values else None

    def _bindings(self, scope: ast.AST) -> dict[str, list[ast.expr | None]]:
        """name -> what `scope` binds it to other than by a def: the assigned value of `x = v`
        (also `x: T = v`, `x = y = v`), or None for any other binding (a parameter, a tuple
        target, a `for` / `with` / `except` / `match` target, an import, a class). Names declared
        `global` / `nonlocal` are not the scope's own. Comprehensions are their own scope."""
        cached = self._binding_cache.get(id(scope))
        if cached is not None:
            return cached
        out: dict[str, list[ast.expr | None]] = {}
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = scope.args
            for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg):
                if arg is not None:
                    out.setdefault(arg.arg, []).append(None)
        body = [ast.Expr(value=scope.body)] if isinstance(scope, ast.Lambda) else scope.body
        declared: set[str] = set()
        assigned: set[int] = set()
        stack = [n for n in body if not isinstance(n, _SCOPES)]
        stack += [n for n in body if isinstance(n, ast.ClassDef)]
        while stack:
            node = stack.pop()
            if isinstance(node, ast.ClassDef):
                out.setdefault(node.name, []).append(None)
                continue
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                declared.update(node.names)
            elif isinstance(node, ast.Assign) or (isinstance(node, ast.AnnAssign)
                                                  and node.value is not None):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        out.setdefault(target.id, []).append(node.value)
                        assigned.add(id(target))
            elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load) \
                    and id(node) not in assigned:
                out.setdefault(node.id, []).append(None)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                out.setdefault(node.name, []).append(None)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    if alias.name != "*":
                        out.setdefault(alias.asname or alias.name.split(".")[0], []).append(None)
            elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
                out.setdefault(node.name, []).append(None)
            elif isinstance(node, ast.MatchMapping) and node.rest:
                out.setdefault(node.rest, []).append(None)
            stack.extend(child for child in ast.iter_child_nodes(node)
                         if not isinstance(child, (*_SCOPES, *_COMPREHENSIONS))
                         or isinstance(child, ast.ClassDef))
        for name in declared:
            out.pop(name, None)
        self._binding_cache[id(scope)] = out
        return out

    def _follow_values(self, values: list[ast.expr | None], depth: int) -> _FuncDef | None:
        """The one def every assigned value in `values` evaluates to, else None."""
        if depth > _MAX_FACTORY_DEPTH or any(v is None for v in values):
            return None
        return _one_def([self._value_def(v, depth) for v in values])

    def _value_def(self, value: ast.expr, depth: int) -> _FuncDef | None:
        """The def `value` evaluates to: a name of one (`x = step`), a lambda, or a call to a
        function of this scan that returns exactly one (`x = make_step()`, `_returned_def`)."""
        if isinstance(value, ast.Await):
            value = value.value
        if isinstance(value, ast.Lambda):
            return self._lambda_def(value)
        if isinstance(value, ast.Name):
            return self._name_def(value, depth + 1)
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            factory = self._name_def(value.func, depth + 1)
            if factory is not None:
                return self.scope_of(factory)._returned_def(factory, depth + 1)
        return None

    def _name_def(self, name: ast.Name, depth: int) -> _FuncDef | None:
        key = (id(self), id(name))
        if key in _FOLLOWING or depth > _MAX_FACTORY_DEPTH:
            return None
        chain = self._chain(name, inclusive=False)
        if chain is None:
            return None
        _FOLLOWING.add(key)
        try:
            return self._lookup_in(name.id, chain, report=False, shadow=True, depth=depth)[0]
        finally:
            _FOLLOWING.discard(key)

    def _returned_def(self, factory: _FuncDef, depth: int) -> _FuncDef | None:
        """The def `factory` returns: every `return` in its own body is `return <name>` or
        `return lambda ...`, and they all evaluate to the same def. A method (a class call such
        as `MyTool()` is indexed to its `_run`) is not a factory. A returned def that calls one
        of the factory's parameters wraps a function this index cannot see (a decorator), so it
        is not taken for that function's body."""
        if id(factory) in self.methods or depth > _MAX_FACTORY_DEPTH:
            return None
        returns = [n for n in _own_walk(factory.body) if isinstance(n, ast.Return)]
        if not returns or not all(isinstance(r.value, (ast.Name, ast.Lambda)) for r in returns):
            return None
        returned = _one_def([self._value_def(r.value, depth) for r in returns])
        if returned is None:
            return None
        a = factory.args
        params = {arg.arg for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg)
                  if arg is not None}
        if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in params
               for n in ast.walk(returned)):
            return None
        return returned

    def _returns_a_def(self, factory: _FuncDef) -> bool:
        """Does `factory` return a function on some path (a lambda, or a name this index reads
        as a def)? A factory of objects (`function_tool(fn)` returning a `FunctionTool`) does
        not: its result was never read as a body, so it is no new gap."""
        return any(isinstance(r.value, ast.Lambda)
                   or (isinstance(r.value, ast.Name) and self._value_def(r.value, 1) is not None)
                   for r in _own_walk(factory.body) if isinstance(r, ast.Return))

    def _lambda_def(self, value: ast.Lambda) -> _FuncDef:
        """A lambda as `def <lambda>(<args>): return <body>`, built once, owned by this module."""
        built = self._lambdas.get(id(value))
        if built is None:
            body = ast.Return(value=value.body, lineno=value.lineno, col_offset=value.col_offset)
            built = ast.FunctionDef(name="<lambda>", args=value.args, body=[body],
                                    decorator_list=[], returns=None)
            built.lineno, built.col_offset = value.lineno, value.col_offset
            self._lambdas[id(value)] = built
            if self.project is not None:
                self.project.owner[id(built)] = self
        return built

    def shadow_reason(self, name: str, site: ast.AST) -> str | None:
        """Why the bare `name` at `site` resolves to nothing when that is worth a gap: it is bound
        in an enclosing function other than by a def while a def of that name exists in the file,
        or it is assigned from a call to a function of this scan that does not return exactly one
        def. None otherwise (including when nothing binds it)."""
        for scope in self._chain(site, inclusive=False) or []:
            if self.scoped.get(id(scope), {}).get(name) or \
                    self.tool_classes.get(id(scope), {}).get(name):
                return None
            values = self._bindings(scope).get(name)
            if not values:
                continue
            for value in values:
                call = value.value if isinstance(value, ast.Await) else value
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
                    factory = self._name_def(call.func, 1)
                    if factory is not None and self.scope_of(factory)._returns_a_def(factory):
                        return (f"assigned from {call.func.id}(...), which does not return"
                                " exactly one function this scan can read")
            if scope is self.tree:
                continue
            if dict.get(self, name) is not None:
                return ("bound in its enclosing function other than by a def (a parameter or"
                        " an assignment), which hides the def of that name")
            return None
        return None

    def class_at(self, name: str, site: ast.AST) -> ast.ClassDef | None:
        """The class `name` refers to at `site`, if this module defines it in a visible scope."""
        chain = self._chain(site, inclusive=False)
        for scope in chain or []:
            found = self.classes.get(id(scope), {}).get(name)
            if found is not None:
                return found
        return None


# D23's bound for TypeScript factories, used for Python ones too: how many names, factory calls
# and returns `Symbols` follows to reach the def a variable holds.
_MAX_FACTORY_DEPTH = 8
# (id(symbols), id(name)) being followed now, so a cycle of aliases or imports ends.
_FOLLOWING: set[tuple[int, int]] = set()
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _one_def(defs: list) -> _FuncDef | None:
    """The def when every entry is that same def, else None (one missing, or two distinct)."""
    if not defs or any(d is None for d in defs) or len({id(d) for d in defs}) != 1:
        return None
    return defs[0]


def _ambiguity_gap(gaps: list[Unresolved], name: str, found, file, line: int | None) -> None:
    detail = (f"{name}: defined more than once in one scope; the first definition"
              f" (line {found.lineno}) is used")
    gap = Unresolved(kind="ambiguous_definition", detail=detail,
                     file=str(file) if file is not None else None, line=line)
    if gap not in gaps:
        gaps.append(gap)


def _is_staticmethod(funcdef: _FuncDef) -> bool:
    return any(_last_name(d) == "staticmethod" for d in funcdef.decorator_list)


def _resolve_call(
    funcdefs, qualified: str | None, caller: _FuncDef, gaps: list[Unresolved] | None = None,
    line: int | None = None, file: str | None = None,
) -> tuple[_FuncDef | None, bool]:
    if isinstance(funcdefs, Symbols):
        return funcdefs.resolve(qualified, caller, gaps, line, file)
    return (funcdefs.get(qualified) if qualified else None), False


def _definition(funcdefs, name: str):
    """Look up a tool/node definition, reporting a lost cross-file body (see lookup_definition)."""
    if isinstance(funcdefs, Symbols):
        return funcdefs.lookup_definition(name)
    return funcdefs.get(name)


def _definition_at(funcdefs, name: str, site: ast.AST, gaps: list[Unresolved] | None,
                   file: str | None, line: int | None):
    """`_definition` for a name used at `site`, resolved as Python resolves it there (D39); a
    same-scope duplicate is reported at the use site (`file`, `line`)."""
    if not isinstance(funcdefs, Symbols):
        return funcdefs.get(name)
    found, ambiguous = funcdefs.lookup_at(name, site)
    if ambiguous and gaps is not None:
        _ambiguity_gap(gaps, name, found, file, line)
    return found


def _action_definition(funcdefs, action: ast.expr, gaps: list[Unresolved] | None,
                       file: str | None, line: int | None):
    """The def a node action runs (D39), or None, which the caller reports.

    A bare name is resolved at the use site. `self.m` / `cls.m` is a method of the class whose
    method encloses the use; `w.m` a method of the class `w` is built from in the scope that
    binds `w` (`w = Worker()`, a class this module defines), and `Worker().m` one of that class;
    `mod.f` with `mod` imported is followed to the scanned module. Any other attribute is not
    matched to a same-named function: the receiver's type is unknown. A call to a function
    that returns one def (`make_node()`, as `x = make_node()` is read) is that def; another call
    keeps the callee-name lookup.
    """
    if not isinstance(funcdefs, Symbols):
        name = _action_funcname(action)
        return funcdefs.get(name) if name else None
    if isinstance(action, ast.Name):
        return _definition_at(funcdefs, action.id, action, gaps, file, line)
    if isinstance(action, ast.Call):
        if isinstance(action.func, ast.Name):
            factory = _definition_at(funcdefs, action.func.id, action.func, gaps, file, line)
            if factory is not None:  # `make()` runs the def the factory returns, if it is one
                returned = funcdefs.scope_of(factory)._returned_def(factory, 1)
                return returned if returned is not None else factory
            return None
        name = _action_funcname(action)
        return _definition(funcdefs, name) if name else None
    if not isinstance(action, ast.Attribute):
        return None
    receiver, attr = action.value, action.attr
    if isinstance(receiver, ast.Name) and receiver.id in ("self", "cls"):
        return _enclosing_method(funcdefs, action, attr)
    if isinstance(receiver, ast.Name):
        cls = _receiver_class(funcdefs, receiver)
        if cls is not None:
            return _class_methods(cls).get(attr)
    if isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name):  # `Worker().go`
        cls = funcdefs.class_at(receiver.func.id, receiver)
        if cls is not None:
            return _class_methods(cls).get(attr)
    dotted = _strict_dotted(action)
    root = dotted.split(".")[0] if dotted else None
    if root is not None and (root in funcdefs.imports or root in funcdefs.module_aliases):
        return funcdefs.lookup_definition(dotted)
    return None


def _class_methods(cls: ast.ClassDef) -> dict[str, _FuncDef]:
    return {m.name: m for m in cls.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _enclosing_method(sym: Symbols, site: ast.AST, attr: str) -> _FuncDef | None:
    """`self.attr` at `site`: a method of the class whose method encloses `site` (a closure in a
    method sees that method's `self`)."""
    for scope in sym._chain(site, inclusive=False) or []:
        table = sym.methods.get(id(scope))
        if table is not None:
            return table.get(attr)
    return None


def _receiver_class(sym: Symbols, receiver: ast.Name) -> ast.ClassDef | None:
    """The class `receiver` holds: every binding of it in the innermost scope that binds it is
    `C(...)` for one class `C` this module defines. None for anything else."""
    for scope in sym._chain(receiver, inclusive=False) or []:
        body = scope.body if isinstance(getattr(scope, "body", None), list) else []
        values = [value for node in _own_walk(body) for targets, value in [_binding(node)]
                  if any(isinstance(t, ast.Name) and t.id == receiver.id for t in targets)]
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            params = scope.args
            every = (*params.posonlyargs, *params.args, *params.kwonlyargs, params.vararg,
                     params.kwarg)
            if any(a is not None and a.arg == receiver.id for a in every):
                return None  # a parameter: its type is the caller's
        if None in sym._bindings(scope).get(receiver.id, []):
            return None  # bound by a `for` / `with` / import ...: not an outer `w = C()`
        if not values:
            continue
        names = {v.func.id for v in values
                 if isinstance(v, ast.Call) and isinstance(v.func, ast.Name)}
        if len(names) != 1 or not all(isinstance(v, ast.Call) for v in values):
            return None
        return sym.class_at(next(iter(names)), receiver)
    return None


def module_symbols(module: PyModule) -> Symbols:
    """The module's symbol table: import-aware inside a scan, local-only for a standalone parse."""
    if module.project is not None:
        return module.project.symbols(module.path)
    return _index_funcdefs(module.tree)


def _index_funcdefs(tree: ast.AST) -> Symbols:
    """Map function name -> its def. First definition wins on duplicate names.

    A class deriving from `BaseTool`/`StructuredTool` (LangChain, CrewAI) is also indexed under its
    class name, mapped to its `_run` (else `_arun`) method, because that is the tool's body and the
    class name is how the tool is referenced (`tools=[MyTool()]`). Every class's methods are also
    recorded so `self.method(...)` inside one of them resolves to that class's method.
    """
    out = Symbols()
    _index_scopes(tree, out)
    stubs = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_overload(node):
                stubs.append(node)
            else:
                out.setdefault(node.name, node)
        elif isinstance(node, ast.ClassDef):
            table = {
                m.name: m
                for m in node.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            for method in table.values():
                out.methods[id(method)] = table
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and any(_last_name(b) in _TOOL_BASES for b in node.bases):
            methods = {
                m.name: m
                for m in node.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            entry = next((methods[n] for n in _TOOL_METHODS if n in methods), None)
            if entry is not None:
                out.setdefault(node.name, entry)
    for node in stubs:  # only a name with no real def keeps its `@overload` stub
        out.setdefault(node.name, node)
    return out


def _is_overload(funcdef: _FuncDef) -> bool:
    """An `@overload` / `@typing.overload` stub: a signature only; the real def follows."""
    return any(_last_name(d) == "overload" for d in funcdef.decorator_list)


def _index_scopes(tree: ast.AST, out: Symbols) -> None:
    """Fill the D39 scope index of `out` (see Symbols), visiting nodes in `ast.walk` order so a
    scope's first definition of a name is the one the flat table would pick among them."""
    out.tree = tree
    queue: deque[tuple[ast.AST, ast.AST]] = deque([(tree, tree)])
    while queue:
        node, scope = queue.popleft()
        for child in ast.iter_child_nodes(node):
            out.enclosing[id(child)] = scope
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.scoped.setdefault(id(scope), {}).setdefault(child.name, []).append(child)
            elif isinstance(child, ast.ClassDef):
                out.classes.setdefault(id(scope), {}).setdefault(child.name, child)
                if any(_last_name(b) in _TOOL_BASES for b in child.bases):
                    methods = _class_methods(child)
                    entry = next((methods[n] for n in _TOOL_METHODS if n in methods), None)
                    if entry is not None:
                        out.tool_classes.setdefault(id(scope), {}).setdefault(child.name, entry)
            queue.append((child, child if isinstance(child, _SCOPES) else scope))
    for names in out.scoped.values():  # `@overload` stubs give way to the real def
        for name, defs in names.items():
            real = [d for d in defs if not _is_overload(d)]
            if real and len(real) < len(defs):
                names[name] = real


def _unresolved(kind: str, call: ast.Call, p: Path) -> Unresolved:
    return Unresolved(kind=kind, detail=ast.unparse(call)[:120], file=str(p), line=call.lineno)


# --------------------------------------------------------------------------- tool-list variables

_LIST_MUTATORS = frozenset({"append", "extend", "insert", "remove", "pop", "clear"})


class _ScopeMap:
    """The scope chain of any node of `tree` (innermost first, module last; a class body is a scope
    only for code directly in it), from a parent map built on first use. For the tables keyed by
    variable name, which have no `Symbols`: a reference is resolved in its own scope (D39)."""

    def __init__(self, tree: ast.AST) -> None:
        self.tree = tree
        self._parent: dict[int, ast.AST] | None = None

    def chain(self, node: ast.AST) -> list[ast.AST] | None:
        """None for a node that is not in the tree (one the parser built)."""
        if self._parent is None:
            self._parent = {id(c): p for p in ast.walk(self.tree) for c in ast.iter_child_nodes(p)}
        cur = self._parent.get(id(node))
        if cur is None:
            return None
        out: list[ast.AST] = []
        while cur is not None:
            if cur is self.tree or (isinstance(cur, _SCOPES)
                                    and (not out or not isinstance(cur, ast.ClassDef))):
                out.append(cur)
            cur = self._parent.get(id(cur))
        return out


@dataclass
class ListIndex:
    """Names bound to a list/tuple literal (or a `+` of them), so `tools=tools` can be resolved.

    `values` maps a name to its first literal assignment. `mutated` holds names that are assigned
    more than once, augmented (`+=`), or mutated in place (`.append(...)`): their literal is still
    followed, but the unknown remainder is reported as Unresolved rather than silently dropped.
    Scope is not modelled (names are matched file-wide), so a collision shows up as "mutated".
    """

    values: dict[str, ast.expr] = field(default_factory=dict)
    mutated: set[str] = field(default_factory=set)
    # `search = SearchTool()` -> {"search": "SearchTool"}: a tool instance held in a variable is
    # referenced by that variable in a tool list, but is analyzed under its class name.
    instances: dict[str, str] = field(default_factory=dict)
    # Every such binding (assignment, class), and the module's scopes, so `instance_at` reads the
    # one a reference sees: twin factory functions each bind their own `t`.
    instance_sites: dict[str, list[tuple[ast.AST, str]]] = field(default_factory=dict)
    scopes: _ScopeMap | None = None

    def instance_at(self, name: str, site: ast.AST) -> str | None:
        """The class `name` holds where it is used at `site`: its binding in the innermost scope
        that binds it, else the file's first binding (`instances`)."""
        sites = self.instance_sites.get(name, [])
        chain = self.scopes.chain(site) if self.scopes is not None and len(sites) > 1 else None
        for scope in chain or []:
            for assign, cls in sites:
                if (self.scopes.chain(assign) or [None])[0] is scope:
                    return cls
        return self.instances.get(name)


def _index_list_vars(tree: ast.AST) -> ListIndex:
    index = ListIndex(scopes=_ScopeMap(tree))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                    index.mutated.add(target.value.id)  # `tools[1] = run_shell`
                if not isinstance(target, ast.Name):
                    continue
                if isinstance(node.value, (ast.List, ast.Tuple, ast.BinOp)):
                    if target.id in index.values:
                        index.mutated.add(target.id)
                    else:
                        index.values[target.id] = node.value
                else:
                    index.mutated.add(target.id)  # rebound to something we can't follow
                    cls = _last_name(node.value.func) if isinstance(node.value, ast.Call) else None
                    if cls and cls[0].isupper():  # CamelCase call: a class instantiation
                        index.instance_sites.setdefault(target.id, []).append((node, cls))
                        index.instances.setdefault(target.id, cls)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            index.mutated.add(node.target.id)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Subscript) \
                and isinstance(node.target.value, ast.Name):
            index.mutated.add(node.target.value.id)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _LIST_MUTATORS
            and isinstance(node.func.value, ast.Name)
        ):
            index.mutated.add(node.func.value.id)
    return index


def _flatten_tool_exprs(
    expr: ast.expr,
    lists: ListIndex | None,
    _seen: frozenset[str] = frozenset(),
    keep: Callable[[ast.expr], bool] | None = None,
) -> tuple[list[ast.expr], list[str]]:
    """Flatten a tools expression to (element exprs, descriptions of unresolvable parts).

    `keep` marks a part the caller reads whole as one element (e.g. a call returning a known set
    of tools), where it would otherwise be an unresolvable part.
    """
    if keep is not None and keep(expr):
        return [expr], []
    if isinstance(expr, (ast.List, ast.Tuple)):
        elements: list[ast.expr] = []
        dynamic: list[str] = []
        for elt in expr.elts:
            if isinstance(elt, ast.Starred):
                sub_e, sub_d = _flatten_tool_exprs(elt.value, lists, _seen, keep)
                elements += sub_e
                dynamic += sub_d
            else:
                elements.append(elt)
        return elements, dynamic
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left_e, left_d = _flatten_tool_exprs(expr.left, lists, _seen, keep)
        right_e, right_d = _flatten_tool_exprs(expr.right, lists, _seen, keep)
        return left_e + right_e, left_d + right_d
    if isinstance(expr, ast.Name) and lists is not None and expr.id in lists.values:
        if expr.id in _seen:  # `tools = tools + [x]` style self-reference
            return [], [expr.id]
        elements, dynamic = _flatten_tool_exprs(
            lists.values[expr.id], lists, _seen | {expr.id}, keep
        )
        if expr.id in lists.mutated:
            dynamic.append(f"{expr.id} (modified after assignment)")
        return elements, dynamic
    return [], [ast.unparse(expr)[:120]]


# --------------------------------------------------------------------------- keyword args


def _kwarg(call: ast.Call, key: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == key:
            return kw.value
    return None


def _str_kwarg(call: ast.Call, key: str) -> str | None:
    value = _kwarg(call, key)
    return _const_str(value) if value is not None else None


class ConstructorVars(dict):
    """`_find_constructor_vars`: variable -> its first binding call, a dict as callers read it.
    `at(ref)` is the binding a reference means: the one in the innermost scope that binds the
    variable (twin factory functions each bind their own `t`), else the first."""

    def __init__(self, tree: ast.AST) -> None:
        super().__init__()
        self.scopes = _ScopeMap(tree)
        self.sites: dict[str, list[tuple[ast.AST, ast.Call]]] = {}

    def at(self, ref: ast.Name) -> ast.Call | None:
        sites = self.sites.get(ref.id, [])
        for scope in (self.scopes.chain(ref) if len(sites) > 1 else None) or []:
            for assign, call in sites:
                if (self.scopes.chain(assign) or [None])[0] is scope:
                    return call
        return self.get(ref.id)


def _find_constructor_vars(tree: ast.AST, names) -> ConstructorVars:
    """Variables bound to a call of one of the constructor `names`: `x = Name(...)` -> {x: call}.

    Also `x: T = Name(...)` and a generic `x = Name[T](...)`. First binding wins in the dict, in
    source order; `ConstructorVars.at` reads the binding a reference sees.
    `names` may be a FrameworkNames (matched through the module's imports).
    """
    out = ConstructorVars(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if not isinstance(value, ast.Call):
            continue
        func = value.func.value if isinstance(value.func, ast.Subscript) else value.func
        if _name_match(func, names):
            for target in targets:
                if isinstance(target, ast.Name):
                    out.setdefault(target.id, value)
                    out.sites.setdefault(target.id, []).append((node, value))
    return out


# --------------------------------------------------------------------------- agent variables (D35)


def _binding(node: ast.AST) -> tuple[list[ast.expr], ast.expr | None]:
    """(targets, value) of `x = v` / `x: T = v`; ([], None) for any other node."""
    if isinstance(node, ast.Assign):
        return node.targets, node.value
    if isinstance(node, ast.AnnAssign) and node.value is not None:
        return [node.target], node.value
    return [], None


def _is_constructor_call(value: ast.expr | None, names) -> bool:
    if not isinstance(value, ast.Call):
        return False
    func = value.func.value if isinstance(value.func, ast.Subscript) else value.func
    return _last_name(func) in names


@dataclass
class AgentVars:
    """Every variable bound to an agent constructor call in a module.

    `first` maps each variable to its first binding, in `ast.walk` order as
    `_find_constructor_vars` gives it: that binding's node id is the variable name, and a reference
    by name (`handoffs=[x]`) targets it, unless the variable is bound in more than one scope: a
    reference then targets the binding in the innermost scope that binds it (`AgentTable.previous`).
    `bindings` lists every binding as (node id, variable, call), so a variable bound again (the
    same local name in two factory functions, or a reassignment) keeps its later agents as
    `var@line` nodes instead of dropping them. `module` maps a variable to the node ids of every
    module-level agent binding it may hold when another file imports it (D35,
    `ExtractionResult.agents`), in source order, `if` / `else` and `try` / `except` branches
    included. One rule, kept simple: every agent binding is listed, unless an unconditional
    non-agent binding follows them all (`worker = worker.clone()` at module level: the variable
    maps to nothing, and the pipeline reports it as not an agent it recognizes). A non-agent
    binding in a branch (`if x: worker = None`) may not run, so it clears nothing; an agent bound
    twice unconditionally keeps both (an over-approximation toward flagging).

    A reference to the variable inside its own binding's call (`worker = Agent(handoffs=[worker])`)
    is evaluated before the name is rebound, so it names the previous binding (see AgentTable).
    """

    first: AgentTable
    bindings: list[tuple[str, str, ast.Call]]
    module: dict[str, list[str]]


class AgentTable(dict):
    """`AgentVars.first`: variable -> its first binding call, a dict as every parser reads it.

    `previous`: id(a Name naming the variable inside its own binding's call) -> the node id of the
    variable's latest earlier agent binding in the same scope, or None when there is none and
    the module imports the name (`from workers import worker` then `worker = Agent(handoffs=
    [worker])` at module level): the reference is then the import (D35). A module-level
    reference that runs before such a first binding (`@worker.tool` on a def above it) reads the
    import too, and maps to None. `ids`: a variable whose first binding rebinds the import that
    way takes the id `var@line`, so its node never shares an id with the import's reference
    (`_is_import_name`); a reference by name elsewhere (later, or in a function) targets it.
    `_local_agent_id` applies both.
    """

    def __init__(self) -> None:
        super().__init__()
        self.previous: dict[int, str | None] = {}
        self.ids: dict[str, str] = {}


def _scoped_statements(tree: ast.Module):
    """(statement, the function, class or module whose body holds it) for every statement, in
    `ast.walk` order."""
    queue: deque[tuple[ast.AST, ast.AST]] = deque([(tree, tree)])
    while queue:
        node, scope = queue.popleft()
        if isinstance(node, ast.stmt):
            yield node, scope
        for child in ast.iter_child_nodes(node):
            queue.append((child, node if isinstance(node, _SCOPES) else scope))


def _eager_walk(body: list[ast.stmt]):
    """Nodes of module-level code that run when the module is imported: everything but the
    bodies of functions and lambdas (their decorators and defaults do run; class bodies run)."""
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stack += [*node.decorator_list, *node.args.defaults,
                      *(d for d in node.args.kw_defaults if d is not None)]
        elif isinstance(node, ast.Lambda):
            stack += [*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)]
        else:
            stack.extend(ast.iter_child_nodes(node))


def _module_statements(body: list[ast.stmt], conditional: bool = False):
    """(statement, conditional) for every module-level statement in source order, including those
    under `if` / `try` / `with`. A statement under `if` or `try` (any part: it may raise before
    or be skipped) is conditional; a `with` body runs whenever the statement does."""
    for stmt in body:
        yield stmt, conditional
        if isinstance(stmt, (ast.If, ast.Try, ast.With)):
            nested = conditional or not isinstance(stmt, ast.With)
            yield from _module_statements(_nested_body(stmt), nested)


def _nested_body(node: ast.stmt) -> list[ast.stmt]:
    """The statements nested in an `if` / `try` / `with`, in source order."""
    body = list(getattr(node, "body", []))
    for handler in getattr(node, "handlers", []):
        body += list(handler.body)
    body += list(getattr(node, "orelse", []))
    body += list(getattr(node, "finalbody", []))
    return body


def _find_agent_bindings(tree: ast.Module, names) -> AgentVars:
    """Every `x = Name(...)` binding of one of the agent constructor `names` (see AgentVars)."""
    first = AgentTable()
    bindings: list[tuple[str, str, ast.Call]] = []
    ids: dict[tuple[int, str], str] = {}
    imported = _import_tables(tree).names
    # (statement, scope, var, call) per binding, in `ast.walk` order.
    found = [(node, scope, target.id, value) for node, scope in _scoped_statements(tree)
             for targets, value in [_binding(node)] if _is_constructor_call(value, names)
             for target in targets if isinstance(target, ast.Name)]
    # Per binding: the latest earlier agent binding of its variable in the same scope (by source
    # position), and the names in its own call that refer to the variable.
    in_scope: dict[tuple[int, str], list[tuple[tuple[int, int], ast.Call]]] = {}
    for node, scope, var, value in found:
        in_scope.setdefault((id(scope), var), []).append(((node.lineno, node.col_offset), value))
    prior: dict[tuple[int, str], ast.Call | None] = {}
    self_refs: dict[tuple[int, str], list[ast.Name]] = {}
    for node, scope, var, value in found:
        here = (node.lineno, node.col_offset)
        earlier = [(at, call) for at, call in in_scope[(id(scope), var)] if at < here]
        prior[(id(value), var)] = max(earlier, key=lambda e: e[0])[1] if earlier else None
        self_refs[(id(value), var)] = [n for n in _own_walk([ast.Expr(value=value)])
                                       if isinstance(n, ast.Name) and n.id == var]
    # Module-level code that runs before a binding reads the import it rebinds (`@worker.tool` on
    # a def above `worker = Agent(...)`), as the binding's own call does.
    early: dict[tuple[int, str], list[ast.Name]] = {}
    eager = [n for n in _eager_walk(tree.body) if isinstance(n, ast.Name)
             and isinstance(n.ctx, ast.Load) and n.id in imported]
    for node, scope, var, value in found:
        if scope is tree and prior[(id(value), var)] is None:
            here = (node.lineno, node.col_offset)
            early[(id(value), var)] = [n for n in eager if n.id == var
                                       and (n.lineno, n.col_offset) < here]
    for _, scope, var, value in found:
        key = (id(value), var)
        to_import = bool(self_refs[key] or early.get(key)) and prior[key] is None \
            and scope is tree and var in imported
        node_id = var if var not in first and not to_import else f"{var}@{value.lineno}"
        if var not in first and to_import:
            first.ids[var] = node_id  # keep the import's reference id free (`_is_import_name`)
        first.setdefault(var, value)
        bindings.append((node_id, var, value))
        ids[key] = node_id
    for _, scope, var, value in found:
        key = (id(value), var)
        for ref in self_refs[key]:
            if prior[key] is not None:
                first.previous[id(ref)] = ids[(id(prior[key]), var)]
            elif scope is tree and var in imported:
                first.previous[id(ref)] = None
        if first.ids.get(var) == ids[key]:
            for ref in early.get(key, []):
                first.previous.setdefault(id(ref), None)
    module: dict[str, list[str]] = {}
    for stmt, conditional in _module_statements(tree.body):
        targets, value = _binding(stmt)
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            node_id = ids.get((id(value), target.id))
            if node_id is not None:
                module.setdefault(target.id, []).append(node_id)
            elif not conditional:  # rebound to a non-agent for good: no agent to import
                module.pop(target.id, None)
    _scope_agent_references(tree, first, found, ids)
    return AgentVars(first=first, bindings=bindings, module=module)


def _scope_agent_references(tree: ast.Module, first: AgentTable, found, ids) -> None:
    """A variable bound in several scopes (`worker = Agent(...)` in two factory functions): a
    reference to it means the binding in the innermost scope that binds it, not the file's first.
    Recorded in `previous` as `_local_agent_id` reads it."""
    by_var: dict[str, dict[int, str]] = {}
    for _, scope, var, value in found:
        by_var.setdefault(var, {}).setdefault(id(scope), ids[(id(value), var)])
    multi = {var: scopes for var, scopes in by_var.items() if len(scopes) > 1}
    if not multi:
        return
    scopes = _ScopeMap(tree)
    for ref in ast.walk(tree):
        if not (isinstance(ref, ast.Name) and isinstance(ref.ctx, ast.Load) and ref.id in multi):
            continue
        for scope in scopes.chain(ref) or []:
            node_id = multi[ref.id].get(id(scope))
            if node_id is not None:
                if node_id != first.ids.get(ref.id, ref.id):
                    first.previous.setdefault(id(ref), node_id)
                break


@dataclass(frozen=True)
class ImportTables:
    """Local names a module binds by import, read as `project._imports_of` reads them.

    `names`: `from m import x [as y]` -> `y` (else `x`). `modules`: `import a.b [as c]` -> `c`
    (else `a`). `star`: the module has a module-level `from m import *` (any `m`), so a name it
    never binds itself may come from there. `local`: every name the module binds anywhere other
    than by import (assignments, parameters, `def` / `class`, loop and `with` targets), plus the
    builtins: such a name is never taken to come from a star import. `origins`: (local name, the
    name it is imported as) for each `from m import x [as y]`, so `framework_names` can tell
    `from agents import function_tool as ft` from an unrelated `ft`.
    """

    names: frozenset[str]
    modules: frozenset[str]
    star: bool = False
    local: frozenset[str] = frozenset()
    origins: frozenset[tuple[str, str]] = frozenset()


def _import_tables(tree: ast.Module) -> ImportTables:
    names: set[str] = set()
    modules: set[str] = set()
    origins: set[tuple[str, str]] = set()
    local: set[str] = set(dir(builtins))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names |= {a.asname or a.name for a in node.names if a.name != "*"}
            origins |= {(a.asname or a.name, a.name) for a in node.names if a.name != "*"}
        elif isinstance(node, ast.Import):
            modules |= {a.asname or a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            local.add(node.id)
        elif isinstance(node, ast.arg):
            local.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                               ast.ExceptHandler)) and node.name:
            local.add(node.name)
    star = any(isinstance(stmt, ast.ImportFrom) and any(a.name == "*" for a in stmt.names)
               for stmt, _ in _module_statements(tree.body))
    return ImportTables(names=frozenset(names), modules=frozenset(modules), star=star,
                        local=frozenset(local), origins=frozenset(origins))


@dataclass(frozen=True)
class FrameworkNames:
    """The framework callables `canonical` (a decorator such as `function_tool`, a tool wrapper
    such as `FunctionTool`) as one module writes them, resolved through its imports
    (`framework_names`).

    `bare`: local name -> canonical name for a bare call or decorator. `from agents import
    function_tool as ft` makes `ft` one. A canonical name not imported, or imported as itself,
    keeps matching as before (a project's own `function_tool`, or one from a star import, is
    still read as the framework's: a decorator's approval is never ignored for the name alone).
    A canonical name imported as an alias of something else (`from m import other as
    function_tool`) is that other thing and does not match. An attribute (`agents.function_tool`,
    `ag.function_tool` for `import agents as ag`) matches by its last name, as before."""

    canonical: frozenset[str]
    bare: Mapping[str, str]

    def match(self, func: ast.expr | None) -> str | None:
        """The canonical name `func` (a callee or a bare decorator) stands for, else None."""
        if isinstance(func, ast.Name):
            return self.bare.get(func.id)
        if isinstance(func, ast.Attribute) and func.attr in self.canonical:
            return func.attr
        return None


def framework_names(names, imports: ImportTables) -> FrameworkNames:
    """`names` as the module with these `imports` names them (see FrameworkNames)."""
    canonical = frozenset(names)
    origins: dict[str, set[str]] = {}
    for local, original in imports.origins:
        origins.setdefault(local, set()).add(original)
    bare = {name: name for name in canonical if name not in origins or name in origins[name]}
    for local in sorted(origins):
        hit = sorted(origins[local] & canonical)
        if hit:
            bare.setdefault(local, hit[0])
    return FrameworkNames(canonical=canonical, bare=bare)


def _original_name(func: ast.expr | None, imports: ImportTables) -> str | None:
    """A callee's last name, or for a bare name imported under an alias (`from m import X as
    Y`, one such import) the name it was imported as: for matching by a pattern (`*Toolset`)
    rather than a fixed set."""
    if isinstance(func, ast.Name):
        originals = sorted({o for local, o in imports.origins if local == func.id})
        if len(originals) == 1:
            return originals[0]
    return _last_name(func) if func is not None else None


def _name_match(func: ast.expr | None, names) -> str | None:
    """The one place a callee is matched to framework `names`: through the module's imports when
    `names` is a FrameworkNames, else by its last name (a plain set, as before)."""
    if isinstance(names, FrameworkNames):
        return names.match(func)
    last = _last_name(func) if func is not None else None
    return last if last in names else None


def _module_framework_names(funcdefs, names):
    """`framework_names` for the module `funcdefs` indexes (cached on it); `names` unchanged when
    the module is not known (a plain dict of defs)."""
    tree = getattr(funcdefs, "tree", None)
    if not isinstance(tree, ast.Module):
        return names
    key = frozenset(names)
    cache = funcdefs.framework_cache
    if key not in cache:
        cache[key] = framework_names(key, _import_tables(tree))
    return cache[key]


def _strict_dotted(expr: ast.expr) -> str | None:
    """`a.b.c` made only of names and attributes, else None (`f().c` is not one)."""
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        base = _strict_dotted(expr.value)
        return f"{base}.{expr.attr}" if base else None
    return None


def _imported_name(expr: ast.expr, imports: ImportTables) -> str | None:
    """D35: an element naming something imported, as written: `w` for `from m import worker as
    w`, `mod.worker` for `import m as mod` or `from pkg import mod`. None for anything else.

    The parser only decides that the name comes from an import; whether it is an agent, and
    which one, is the pipeline's resolution across files. A bare module name (`import m` ->
    `m`) is not an agent, so it is not one.

    In a module with a module-level `from m import *`, a bare name the module never binds itself
    (see `ImportTables.local`) and does not import explicitly is taken to come from the star
    import: the pipeline resolves it, or reports why it cannot. A dotted name is not followed
    through a star import."""
    if isinstance(expr, ast.Name):
        if expr.id in imports.names:
            return expr.id
        return expr.id if imports.star and expr.id not in imports.local else None
    dotted = _strict_dotted(expr) if isinstance(expr, ast.Attribute) else None
    if dotted is None:
        return None
    root = dotted.split(".")[0]
    return dotted if root in imports.names or root in imports.modules else None


def _is_import_name(node_id: str, imports: ImportTables) -> bool:
    """Could `node_id` be the name of an imported agent (an AgentRef this file may record)? A
    node this file creates under a free-chosen id (`.as_tool(tool_name="worker")`) must not share
    an id with a ref's edge endpoint (D35), so such an id is suffixed when this holds."""
    root = node_id.split(".")[0]
    if "." in node_id:
        return root in imports.names or root in imports.modules
    return root in imports.names or (imports.star and root not in imports.local)


def _add_agent_ref(result: ExtractionResult, name: str, line: int | None,
                   weak: bool = False) -> None:
    """Record an imported agent this file's edges name; one per name (its first reference). A
    name referenced both weakly and not is a strong ref (see AgentRef.weak)."""
    for ref in result.agent_refs:
        if ref.name == name:
            ref.weak = ref.weak and weak
            return
    result.agent_refs.append(AgentRef(name=name, line=line, weak=weak))


def _local_agent_id(expr: ast.expr | None, agent_vars) -> str | None:
    """The node id of the local agent the bare name `expr` means where it is written, through
    the AgentTable (`previous`, `ids`), or None: not a local agent variable, or a reference that
    reads the import the variable rebinds. Every parser site that maps a name to a local agent
    goes through here, so a rebound import (`worker = Agent(handoffs=[worker])`) is the local
    `worker@line` after the rebinding and in functions, and the import before it."""
    if not isinstance(expr, ast.Name) or expr.id not in agent_vars:
        return None
    previous = getattr(agent_vars, "previous", {})
    if id(expr) in previous:
        return previous[id(expr)]
    return getattr(agent_vars, "ids", {}).get(expr.id, expr.id)


def local_agent_ids(found: AgentVars) -> set[str]:
    """Node ids of every local agent binding (not the variable names: see AgentTable.ids)."""
    return {node_id for node_id, _, _ in found.bindings}


def _agent_target(expr: ast.expr | None, agent_vars, imports: ImportTables,
                  result: ExtractionResult, weak: bool = False) -> str | None:
    """The node id an agent reference names: a local agent variable, else an imported name
    (recorded as an AgentRef, D35, `weak` as given; its node comes from the defining file). None
    for anything else, which the caller reports."""
    if expr is None:
        return None
    local = _local_agent_id(expr, agent_vars)
    if local is not None:
        return local
    name = _imported_name(expr, imports)
    if name is not None:
        _add_agent_ref(result, name, getattr(expr, "lineno", None), weak)
    return name


def _imports_any(tree: ast.AST, packages) -> bool:
    """Does the module import (absolutely) any of `packages` or a submodule of one?"""

    def matches(name: str) -> bool:
        return any(name == pkg or name.startswith(pkg + ".") for pkg in packages)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if matches(node.module):
                return True
        elif isinstance(node, ast.Import) and any(matches(a.name) for a in node.names):
            return True
    return False


def _is_true(expr: ast.expr | None) -> bool:
    return isinstance(expr, ast.Constant) and expr.value is True


def _unwrap_tools(
    expr: ast.expr | None,
    lists: ListIndex | None,
    wrappers,
    approval_kw: str | None = None,
    bound: dict[str, ast.Call] | None = None,
) -> tuple[ast.List | None, set[str], list[str]]:
    """Strip framework tool wrappers from a tool-list expression.

    `Tool(fn, requires_approval=True)` / `FunctionTool(fn, ...)` / `FunctionTool(func=fn)` become
    `fn`, so the shared linker scans the real function body. Returns (a list of the unwrapped
    elements, names whose wrapper sets `approval_kw=True`, details of unresolvable parts). The
    caller reports the unresolvable parts, since the returned list no longer contains them.
    `bound` maps variables to the wrapper call they hold (`t = FunctionTool(fn)`; tools=[t]).
    `wrappers` may be a FrameworkNames, so an import alias (`FunctionTool as FT`) is a wrapper too.
    """
    if expr is None:
        return None, set(), []
    elements, dynamic = _flatten_tool_exprs(expr, lists)
    unwrapped: list[ast.expr] = []
    approved: set[str] = set()
    for element in elements:
        if isinstance(element, ast.Name) and bound and element.id in bound:
            element = (bound.at(element) if isinstance(bound, ConstructorVars)
                       else bound[element.id])
        if isinstance(element, ast.Call) and _name_match(element.func, wrappers):
            inner = (element.args[0] if element.args else None) or _kwarg(element, "func") \
                or _kwarg(element, "function")
            if inner is not None:
                if approval_kw and _is_true(_kwarg(element, approval_kw)):
                    name = _action_funcname(inner)
                    if name:
                        approved.add(name)
                element = inner
        unwrapped.append(element)
    return ast.List(elts=unwrapped, ctx=ast.Load()), approved, dynamic


def _link_imported_wrappers(
    owner_id: str,
    tools: ast.List | None,
    module: PyModule,
    wrappers,
    approval_kw: str | None,
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
    line: int,
    name_kw: str | None = None,
    on_wrapper: Callable[[str, ast.Call, Path], None] | None = None,
) -> tuple[ast.List | None, set[str], set[str]]:
    """A tool wrapper bound in another scanned file: `diag = FunctionTool(fn, ...)` in tools.py,
    `from tools import diag` (or `import tools` and `tools.diag`) here, `tools=[diag]`.

    Linked exactly as `_unwrap_tools` links a local one: the import is followed to its binding
    (`ProjectIndex.resolve_binding`), the wrapped function's body is scanned in the defining file,
    and `approval_kw` is read on the wrapper call there. Only inside a scan (`module.project`).
    Returns (the elements left for the ordinary linker, approved tool ids, linked tool ids).

    An imported name bound to a function or class, or leading outside the scan, is left to the
    ordinary linker (the cross-file tool resolver). One bound by an assignment that is not a
    wrapper call this parser knows (`diag = make_tool(fn)`), in a file that cannot be parsed, or
    whose wrapped function cannot be named, is reported as `unresolved_tool` and also left to the
    ordinary linker, so the tool still exists (classified by its name) and the gap is visible.

    `name_kw`: a literal keyword of the wrapper call that names the tool (`name_override=`),
    else the wrapped function's name. `on_wrapper(tool id, wrapper call, defining file)` lets a
    parser read its own marks on the call there (approval that is not a plain `True`,
    guardrails).
    """
    project = module.project
    if tools is None or project is None:
        return tools, set(), set()
    sym = module_symbols(module)
    kept: list[ast.expr] = []
    approved: set[str] = set()
    linked: set[str] = set()
    for element in tools.elts:
        name = _strict_dotted(element) if isinstance(element, (ast.Name, ast.Attribute)) else None
        root = name.split(".")[0] if name else None
        if name is None or dict.get(sym, root) is not None or not (
                root in sym.imports or ("." in name and root in sym.module_aliases)) \
                or _bound_locally(sym, root, element):
            kept.append(element)
            continue
        found = _wrapper_bindings(project, sym, name)
        if found is None:
            kept.append(element)
            continue
        path, calls = found
        there = wrappers
        if isinstance(wrappers, FrameworkNames):  # the calls are written in the defining file
            there = _module_framework_names(project.symbols(path), wrappers.canonical)
        inners = [(c, _wrapped_function(c) if _name_match(c.func, there) else None)
                  for c in calls]
        if not inners or any(inner is None for _, inner in inners):
            result.unresolved.append(Unresolved(
                kind="unresolved_tool",
                detail=f"{name}: its binding in another file could not be followed to the "
                       "function it wraps; the tool's body is not analyzed",
                file=str(p), line=line,
            ))
            kept.append(element)
            continue
        for call, inner in inners:
            tool_id = _action_funcname(inner)
            named = _str_kwarg(call, name_kw) if name_kw else None
            if named and isinstance(inner, (ast.Name, ast.Attribute)):
                tool_id = named
                _ensure_tool_node(named, project.symbols(path), result, node_ids, p, line,
                                  site=inner, name=_action_funcname(inner))
                result.edges.append(Edge(source=owner_id, target=named,
                                         kind=EdgeKind.DELEGATION))
            else:
                _link_tools(owner_id, ast.List(elts=[inner], ctx=ast.Load()),
                            project.symbols(path), result, node_ids, p, line)
            linked.add(tool_id)
            if on_wrapper is not None:
                on_wrapper(tool_id, call, path)
            if approval_kw and _is_true(_kwarg(call, approval_kw)):
                approved.add(tool_id)
    return ast.List(elts=kept, ctx=ast.Load()), approved, linked


def _bound_locally(sym: Symbols, name: str, site: ast.AST) -> bool:
    """Is `name` bound (by a def or otherwise) in a function enclosing `site`? Then it is that
    local binding, not the module's import of the name."""
    chain = sym._chain(site, inclusive=False) or []
    return any(name in sym.scoped.get(id(scope), {}) or name in sym._bindings(scope)
               for scope in chain if scope is not sym.tree)


def _wrapped_function(call: ast.Call) -> ast.expr | None:
    """The function a `Wrapper(fn, ...)` / `Wrapper(func=fn)` wraps, if it can be named."""
    inner = (call.args[0] if call.args else None) or _kwarg(call, "func") \
        or _kwarg(call, "function")
    return inner if inner is not None and _action_funcname(inner) else None


def _wrapper_bindings(project, sym, name: str) -> tuple[Path, list[ast.Call]] | None:
    """(defining file, the calls its module-level `name = <call>` bindings hold: every such
    binding, in source order, branches included). The list is empty when a binding is not a
    call, or the file cannot be parsed. None when the import does not lead to an assignment in
    the scan (a function, a class, a module outside it): not `_link_imported_wrappers`' case."""
    binding = project.resolve_binding(sym, name)
    if binding is None:
        return None
    path, var = binding
    try:
        tree = project.module(path).tree
    except (ValueError, OSError):
        return path, []
    values = []
    for stmt, _ in _module_statements(tree.body):
        targets, value = _binding(stmt)
        if any(isinstance(t, ast.Name) and t.id == var for t in targets):
            values.append(value)
    if not values:
        return None
    if not all(isinstance(v, ast.Call) for v in values):
        return path, []
    return path, values


# --------------------------------------------------------------------------- body scanning


def _open_mode(call: ast.Call) -> str | None:
    """Resolve open()'s mode when it is a literal (2nd positional arg or mode= keyword)."""
    mode: object = None
    if len(call.args) >= 2 and isinstance(call.args[1], ast.Constant):
        mode = call.args[1].value
    for kw in call.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
            mode = kw.value.value
    return f"mode={mode}" if isinstance(mode, str) else None


def _is_sanitizer(call: ast.Call) -> bool:
    return _dotted_name(call.func) in _SANITIZER_DOTTED or _last_name(call.func) in _SANITIZER_BARE


def _refs_tainted(expr: ast.expr, tainted: set[str]) -> bool:
    """Does `expr` reference a tainted name, not counting names inside a sanitizer call?"""
    if isinstance(expr, ast.Call) and _is_sanitizer(expr):
        return False  # a sanitized subtree lets no taint escape
    if isinstance(expr, ast.Name):
        return expr.id in tainted
    return any(_refs_tainted(child, tainted) for child in ast.iter_child_nodes(expr))


def _param_names(funcdef: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    a = funcdef.args
    # `self`/`cls` are the instance, not model-supplied input; counting them would taint every
    # `self.attr` read in a class-based tool. Framework-injected context objects (a RunContext, an
    # ADK ToolContext, a cancellation token) are not chosen by the model either. `*args` /
    # `**kwargs` are input like any parameter.
    every = (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg)
    return {
        arg.arg
        for arg in every
        if arg is not None and arg.arg not in _NOT_INPUT_PARAMS and not _is_context(arg)
    }


_NOT_INPUT_PARAMS = frozenset({"self", "cls", "tool_context"})  # tool_context: ADK's convention
_CONTEXT_TYPES = frozenset({
    "RunContext",  # Pydantic AI
    "RunContextWrapper",  # OpenAI Agents SDK
    "ToolContext", "CallbackContext", "InvocationContext",  # Google ADK
    "CancellationToken",  # AutoGen
})


def _is_context(arg: ast.arg) -> bool:
    annotation = arg.annotation
    if isinstance(annotation, ast.Subscript):  # RunContext[Deps]
        annotation = annotation.value
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        return annotation.value.split("[")[0].split(".")[-1] in _CONTEXT_TYPES  # "RunContext[X]"
    return annotation is not None and _last_name(annotation) in _CONTEXT_TYPES


def _tainted_names(
    funcdef: ast.FunctionDef | ast.AsyncFunctionDef, initial: set[str]
) -> set[str]:
    """Names in `funcdef` reached by the `initial` tainted names (parameters), via assignments.

    Intra-procedural forward taint (VIPER-MCP style): taint propagates monotonically through
    assignments to fixpoint (order/loop independent, conservative). A value passed through a
    sanitizer call does not propagate.
    """
    tainted = set(initial)
    if not tainted:
        return tainted

    assigns = [node for node in ast.walk(funcdef) if isinstance(node, (ast.Assign, ast.AugAssign))]
    changed = True
    while changed:
        changed = False
        for assign in assigns:
            if not _refs_tainted(assign.value, tainted):
                continue
            targets = assign.targets if isinstance(assign, ast.Assign) else [assign.target]
            for target in targets:
                for name in (n.id for n in ast.walk(target) if isinstance(n, ast.Name)):
                    if name not in tainted:
                        tainted.add(name)
                        changed = True
    return tainted


def _call_is_tainted(call: ast.Call, tainted: set[str]) -> bool:
    args = (*call.args, *(k.value for k in call.keywords))
    return any(_refs_tainted(arg, tainted) for arg in args)


def _params_receiving_taint(
    call: ast.Call,
    target: ast.FunctionDef | ast.AsyncFunctionDef,
    tainted: set[str],
    bound: bool = False,
) -> set[str]:
    """Which of `target`'s parameters receive a tainted argument at this call site.

    `bound`: the call is `self.m(...)`, so the first parameter is the instance, not argument 0.
    """
    a = target.args
    positional = [p.arg for p in (*a.posonlyargs, *a.args)][1 if bound else 0:]
    every = _param_names(target)
    out: set[str] = set()
    for i, arg in enumerate(call.args):
        if not _refs_tainted(arg, tainted):
            continue
        if isinstance(arg, ast.Starred):
            return every  # *args of unknown length: any parameter may receive it
        if i < len(positional):
            out.add(positional[i])
        elif a.vararg is not None:
            out.add(a.vararg.arg)
    for kw in call.keywords:
        if not _refs_tainted(kw.value, tainted):
            continue
        if kw.arg is None:
            return every  # **kwargs of unknown keys
        if kw.arg in every:
            out.add(kw.arg)
        elif a.kwarg is not None:
            out.add(a.kwarg.arg)
    return out & _param_names(target)  # never the instance or an injected context


def _param_tainted_calls(
    root: ast.FunctionDef | ast.AsyncFunctionDef,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] | None = None,
    clean: set[str] | None = None,
) -> set[int]:
    """Ids of Call nodes reached by `root`'s own parameters, following local helpers.

    The root's parameters are tainted. When a tainted argument is passed to a locally defined
    helper (a bare-name call resolved via `funcdefs`), the helper parameter that receives it is
    tainted too, and the helper's calls are analyzed the same way, to fixpoint. Without this, a
    tool that hands its argument to `_exec(cmd)` which runs a shell looked like a hardcoded command.
    Tainted parameter sets only grow and are finite, so this terminates.

    `clean`: root parameters checked against an allowlist before any use (D18); not tainted. A
    helper's own guards (`_guarded_params`) likewise keep the parameters they check clean there.
    """
    # Not `funcdefs or {}`: an empty Symbols is falsy but still resolves imports.
    funcdefs = {} if funcdefs is None else funcdefs
    seeds: dict[int, set[str]] = {id(root): _param_names(root) - (clean or set())}
    queue = [root]
    tainted_calls: set[int] = set()
    while queue:
        current = queue.pop()
        names = _tainted_names(current, seeds[id(current)])
        if not names:
            continue
        for node in ast.walk(current):
            if not isinstance(node, ast.Call) or not _call_is_tainted(node, names):
                continue
            tainted_calls.add(id(node))
            target, bound = _resolve_call(funcdefs, _dotted_name(node.func), current)
            if target is None:
                continue
            received = _params_receiving_taint(node, target, names, bound)
            received -= _guarded_params(target)
            known = seeds.setdefault(id(target), set())
            if not received <= known:
                known |= received
                queue.append(target)
    return tainted_calls


# Calls whose result is still "the input" for an allowlist check: they only reshape the value
# (the Python counterpart of the TypeScript `_CONVERSIONS`, D15).
_CONVERSIONS = frozenset({
    "str", "urlparse", "urlsplit", "urllib.parse.urlparse", "urllib.parse.urlsplit", "unquote",
    "urllib.parse.unquote", "Path", "pathlib.Path", "os.path.basename", "os.path.normpath",
    "os.path.abspath", "os.path.realpath", "os.path.join", "os.path.dirname", "os.path.splitext",
})
# `urlparse(url).hostname in ALLOWED_HOSTS` checks where the request goes: it validates `url` for
# network egress, the canonical SSRF allowlist.
_URL_PARSERS = frozenset({"urlparse", "urlsplit", "urllib.parse.urlparse", "urllib.parse.urlsplit"})
_URL_PARTS = frozenset({"hostname", "netloc"})


def _is_direct(expr: ast.expr, names: set[str]) -> bool:
    """Is `expr` the input itself (D15): a name in `names`, a part of one, a method on one or a
    conversion of one? Results of other calls (`requests.get(url).status_code`) are not."""
    if isinstance(expr, ast.Name):
        return expr.id in names
    if isinstance(expr, (ast.Attribute, ast.Subscript)):
        return _is_direct(expr.value, names)
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Attribute) and _is_direct(expr.func.value, names):
            return True  # `url.lower()`, `cmd.strip()`
        if _dotted_name(expr.func) in _CONVERSIONS and expr.args:
            return _is_direct(expr.args[0], names)
    return False


def _direct_names(funcdef: _FuncDef, initial: set[str]) -> set[str]:
    """Names in `funcdef` that hold the input itself: the seeds and names assigned from them
    through `_is_direct` expressions only (strict tracking, used for allowlist checks)."""
    names = set(initial)
    assigns = [n for n in ast.walk(funcdef) if isinstance(n, ast.Assign)]
    changed = bool(names)
    while changed:
        changed = False
        for assign in assigns:
            if not _is_direct(assign.value, names):
                continue
            for target in assign.targets:
                if isinstance(target, ast.Name) and target.id not in names:
                    names.add(target.id)
                    changed = True
    return names


def _direct_flow(root: _FuncDef, funcdefs) -> dict[int, set[str]]:
    """Strict input names per function: the root's parameters, followed into the helpers that
    receive one of them as an argument (so a guard factored into a helper is still seen)."""
    funcdefs = {} if funcdefs is None else funcdefs
    seeds: dict[int, set[str]] = {id(root): _param_names(root)}
    out: dict[int, set[str]] = {}
    queue = [root]
    while queue:
        current = queue.pop()
        names = _direct_names(current, seeds[id(current)])
        out[id(current)] = names
        if not names:
            continue
        for node in ast.walk(current):
            if not isinstance(node, ast.Call):
                continue
            target, bound = _resolve_call(funcdefs, _dotted_name(node.func), current)
            if target is None:
                continue
            a = target.args
            positional = [p.arg for p in (*a.posonlyargs, *a.args)][1 if bound else 0:]
            received = {
                positional[i] for i, arg in enumerate(node.args)
                if i < len(positional) and not isinstance(arg, ast.Starred)
                and _is_direct(arg, names)
            }
            received |= {
                k.arg for k in node.keywords if k.arg is not None and _is_direct(k.value, names)
            }
            received &= _param_names(target)
            known = seeds.setdefault(id(target), set())
            if not received <= known:
                known |= received
                queue.append(target)
    return out


def _allowlist_lookups(test: ast.expr, direct: set[str]) -> list[ast.expr]:
    """The values `test` looks up in an allowlist: `x in ALLOWED` / `x not in ALLOWED` where x is
    the input itself and the collection is not input-derived nor a string (a substring test)."""
    out = []
    for node in ast.walk(test):
        if not (isinstance(node, ast.Compare) and len(node.ops) == 1
                and isinstance(node.ops[0], (ast.In, ast.NotIn))):
            continue
        collection = node.comparators[0]
        if isinstance(collection, (ast.Constant, ast.JoinedStr)):
            continue
        if _is_direct(node.left, direct) and not _refs_tainted(collection, direct):
            out.append(node.left)
    return out


def _guards_rejection(statement: ast.If, direct: set[str]) -> bool:
    """D16: an allowlist lookup of the input in the condition of an `if` with a branch that
    raises (not a raise inside a function defined there)."""
    raises = any(
        isinstance(n, ast.Raise) for branch in (statement.body, statement.orelse)
        for n in _own_walk(branch)
    )
    return raises and bool(_allowlist_lookups(statement.test, direct))


def _guarded_params(funcdef: _FuncDef) -> frozenset[str]:
    """Parameters made clean by a guard (D18): an allowlist guard directly in the body (not
    nested), before any other use of the parameter, on the parameter itself
    (`if cmd not in ALLOWED: raise`) or on where its URL points (`urlparse(url).hostname`)."""
    params = _param_names(funcdef)
    used: set[str] = set()
    cleaned: set[str] = set()
    for statement in funcdef.body:
        if isinstance(statement, ast.If) and _guards_rejection(statement, params):
            for value in _allowlist_lookups(statement.test, params):
                name = _guarded_name(value)
                if name in params and name not in used:
                    cleaned.add(name)
        used |= {n.id for n in ast.walk(statement) if isinstance(n, ast.Name)}
    return frozenset(cleaned)


def _guarded_name(value: ast.expr) -> str | None:
    if isinstance(value, ast.Name):
        return value.id
    if (
        isinstance(value, ast.Attribute) and value.attr in _URL_PARTS
        and isinstance(value.value, ast.Call) and _dotted_name(value.value.func) in _URL_PARSERS
        and len(value.value.args) == 1 and isinstance(value.value.args[0], ast.Name)
    ):
        return value.value.args[0].id
    return None


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _own_walk(body: list[ast.stmt]):
    """Nodes of a statement list, not entering functions or classes defined there (their code does
    not run where they are defined)."""
    stack = [node for node in body if not isinstance(node, _SCOPES)]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(child for child in ast.iter_child_nodes(node)
                     if not isinstance(child, _SCOPES))


def _scan_body(
    funcdef: ast.FunctionDef | ast.AsyncFunctionDef | None,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    *,
    gaps: list[Unresolved] | None = None,
    file: str | None = None,
) -> tuple[list[CallEvidence], bool, bool]:
    """Scan a function body for (calls, has_rejection, has_allowlist_check), interprocedurally.

    Follows bare-name calls into locally-defined functions (module-local call-graph expansion), so a
    dangerous operation factored into a helper the node calls is still attributed to the node. A
    visited set guards against recursion/mutual-recursion cycles, and the transitive closure is
    bounded by `_MAX_INTERPROC_FUNCS`. Only bare-name calls resolve — a dotted call (`obj.foo()`) is
    not followed, since the receiver's type cannot be resolved statically (documented limitation).

    A missing funcdef (unresolved/imported action) yields empty/False signals. `has_rejection` marks
    a raise/assert anywhere in the node or a helper it calls. `has_allowlist_check` marks an
    allowlist guard (D15, D16, the same rule as TypeScript): `if <input> not in ALLOWED: raise`,
    where the input itself is the value looked up (not `";" in cmd`, a blocklist, nor a value
    derived by a call such as `requests.get(url).status_code`), the comparison is in the condition
    of an `if` with a branch that raises, and the collection is not input-derived. A guard on a
    whole parameter, directly in the tool body and before any other use of it, also makes that
    parameter clean (D18), so only the unchecked inputs reach the tool's calls as taint; the same
    holds in a helper for the parameters it checks first. A check in a separate validator
    (`validate(cmd); run(cmd)`) is an allowlist check but cleans nothing.
    """
    if funcdef is None:
        return [], False, False

    # Which calls (in the tool's body or in local helpers it passes its input to) are reached by
    # the tool's own parameters, and which names in each function are the input itself.
    cleaned = _guarded_params(funcdef)
    tainted_call_ids = _param_tainted_calls(funcdef, funcdefs, cleaned)
    direct_names = _direct_flow(funcdef, funcdefs)

    calls: list[CallEvidence] = []
    has_rejection = False
    has_allowlist_check = False
    visited: set[int] = set()
    worklist: list[ast.FunctionDef | ast.AsyncFunctionDef] = [funcdef]

    while worklist and len(visited) < _MAX_INTERPROC_FUNCS:
        current = worklist.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        direct = direct_names.get(id(current), set())
        for node in ast.walk(current):
            if isinstance(node, ast.Call):
                qualified = _dotted_name(node.func)
                if qualified is None:
                    continue
                detail = _open_mode(node) if qualified == "open" else None
                calls.append(
                    CallEvidence(
                        qualified_name=qualified,
                        line=node.lineno,
                        detail=detail,
                        tainted=id(node) in tainted_call_ids,
                    )
                )
                # Follow into a local function (bare-name calls only key into funcdefs).
                target, _ = _resolve_call(funcdefs, qualified, current, gaps, node.lineno, file)
                if target is not None and id(target) not in visited:
                    worklist.append(target)
            elif isinstance(node, (ast.Raise, ast.Assert)):
                has_rejection = True
            elif isinstance(node, ast.If) and direct and _guards_rejection(node, direct):
                has_allowlist_check = True

    truncated = any(id(f) not in visited for f in worklist)
    if truncated:
        # The helper-function budget ran out with helpers still unread. A guard cannot make the
        # node a boundary (D18): an unchecked input may reach a dangerous call in an unread helper.
        has_allowlist_check = False
    if gaps is not None and truncated:
        # Say so rather than let a capability hidden in an unread helper read as "not present".
        gaps.append(
            Unresolved(
                kind="analysis_limit",
                detail=f"{funcdef.name}: stopped after {_MAX_INTERPROC_FUNCS} helper functions",
                file=file,
                line=funcdef.lineno,
            )
        )
    return calls, has_rejection, has_allowlist_check


# --------------------------------------------------------------------------- node / tool linking


def _add_node(result: ExtractionResult, node_ids: set[str], node: Node) -> None:
    """Add a node, keeping ids unique (first definition wins; duplicates surfaced)."""
    if node.id in node_ids:
        result.unresolved.append(
            Unresolved(
                kind="duplicate_node_name",
                detail=node.id,
                file=node.provenance.file,
                line=node.provenance.line,
            )
        )
        return
    node_ids.add(node.id)
    result.nodes.append(node)


def _warn_distinct_tool(tool_name, looked_up, funcdefs, result, node_ids, p, line, ref, site):
    """A tool node is shared by name. When this use means a different def than the one the node
    was made from (same-named nested tools in twin builders), only the first body is analyzed:
    report it (`duplicate_node_name`) rather than let the second pass as the first."""
    if not isinstance(funcdefs, Symbols) or ref or not isinstance(site, ast.Name):
        return
    made = funcdefs.tool_defs.get((id(node_ids), tool_name))
    here = funcdefs.lookup_at(looked_up, site)[0]
    if made is None or made[0] is not node_ids or here is None or here is made[1]:
        return
    gap = Unresolved(
        kind="duplicate_node_name",
        detail=f"{tool_name}: a different function of this name (line {here.lineno}) is already"
               f" a tool node (line {made[1].lineno}); the one node stands for both and only the"
               " first body is analyzed",
        file=str(p), line=line,
    )
    if gap not in result.unresolved:
        result.unresolved.append(gap)


def _ensure_tool_node(
    tool_name: str,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
    line: int,
    ref: str | None = None,
    site: ast.AST | None = None,
    name: str | None = None,
) -> None:
    """Create a TOOL node once; a tool shared across agents is reused, not flagged as duplicate.

    `ref` is the dotted name the tool was referenced by when it differs from `tool_name` (e.g.
    `tools.run_shell`), so an imported module's tool can be found. A tool defined in another file
    of the scan is located at its definition there. Origin defaults to "langgraph" (the historical
    value); framework parsers that reuse this helper normalize the origin on their nodes afterward.

    `site`: where the bare name is used, so it is resolved by scope (D39). A name whose only
    definitions are in functions or classes that do not enclose the use is `unresolved_tool`.
    `name`: the bare name to resolve at `site` when the tool's id is another (`function_tool(fn,
    name_override="x")`), else `tool_name`.

    A `site` that is an attribute (`tools=[obj.run]`) resolves as a node action does (D39,
    `_action_definition`): `self.` / `cls.` in the class, a receiver built from a class of the
    module, or a module imported here. Anything else is `unresolved_tool` when a def of that name
    exists in the file, never that def: the receiver's type is unknown.
    """
    looked_up = name or tool_name
    if tool_name in node_ids:
        _warn_distinct_tool(tool_name, looked_up, funcdefs, result, node_ids, p, line, ref, site)
        return
    funcdef = _definition(funcdefs, ref) if ref else None
    if isinstance(site, ast.Attribute):
        funcdef = _action_definition(funcdefs, site, result.unresolved, str(p), line)
        if funcdef is None and dict.get(funcdefs, site.attr) is not None:
            result.unresolved.append(Unresolved(
                kind="unresolved_tool",
                detail=f"{ast.unparse(site)[:80]}: the receiver's type is not known, so it is not"
                       f" matched to a function named {site.attr}; the tool's body is not"
                       " analyzed",
                file=str(p), line=line,
            ))
    elif funcdef is None and site is not None:
        funcdef = _definition_at(funcdefs, looked_up, site, result.unresolved, str(p), line)
        reason = (funcdefs.shadow_reason(looked_up, site)
                  if funcdef is None and isinstance(funcdefs, Symbols) else None)
        if reason is None and funcdef is None and dict.get(funcdefs, looked_up) is not None:
            reason = "its only definitions are in functions or classes that do not enclose this use"
        if reason is not None:
            result.unresolved.append(Unresolved(
                kind="unresolved_tool",
                detail=f"{looked_up}: {reason}; the tool's body is not analyzed",
                file=str(p), line=line,
            ))
    elif funcdef is None:
        funcdef = _definition(funcdefs, tool_name)
    file, at = str(p), line
    if funcdef is not None and isinstance(funcdefs, Symbols):
        owner = funcdefs.scope_of(funcdef).path
        if owner is not None and owner != p:
            file, at = str(owner), funcdef.lineno
    detected, has_rejection, has_allowlist = _scan_body(
        funcdef, funcdefs, gaps=result.unresolved, file=file
    )
    node_ids.add(tool_name)
    if funcdef is not None and isinstance(funcdefs, Symbols):
        funcdefs.tool_defs[(id(node_ids), tool_name)] = (node_ids, funcdef)
    result.nodes.append(
        Node(
            id=tool_name,
            kind=NodeKind.TOOL,
            name=tool_name,
            provenance=Provenance(origin="langgraph", file=file, line=at),
            detected_calls=detected,
            has_rejection=has_rejection,
            has_allowlist_check=has_allowlist,
        )
    )
    # A tool that returns Command(goto=...) is a handoff tool (the swarm pattern) — link the target.
    if funcdef is not None:
        _link_control_handoffs(funcdef, tool_name, result, p)


def _link_tools(
    owner_id: str,
    tools_expr: ast.expr | None,
    funcdefs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    result: ExtractionResult,
    node_ids: set[str],
    p: Path,
    line: int,
    lists: ListIndex | None = None,
) -> None:
    """Create TOOL nodes + DELEGATION edges from owner_id for each tool in a tool-list expression.

    Accepts a list/tuple literal, a ToolNode([...]) wrapper (unwrapped to its list), or a variable
    bound to such a literal (resolved via `lists`; also `a + b` and `*splat`). Anything that cannot
    be resolved (a function call, a comprehension, an in-place-mutated list's extra items) is
    surfaced as Unresolved rather than guessed, while the resolvable part is still linked.
    """
    if tools_expr is None:
        return  # e.g. a factory call with no tools argument -> model the agent node only.

    if isinstance(tools_expr, ast.Call) and _name_match(
            tools_expr.func, _module_framework_names(funcdefs, {"ToolNode"})):
        tools_expr = tools_expr.args[0] if tools_expr.args else None
        if tools_expr is None:
            result.unresolved.append(
                Unresolved(kind="dynamic_tool_list", detail="<empty>", file=str(p), line=line)
            )
            return

    elements, dynamic = _flatten_tool_exprs(tools_expr, lists)
    for detail in dynamic:
        result.unresolved.append(
            Unresolved(kind="dynamic_tool_list", detail=detail, file=str(p), line=line)
        )

    for element in elements:
        tool_name = _action_funcname(element)
        if (
            lists is not None
            and isinstance(element, ast.Name)
            and tool_name not in funcdefs
            and tool_name in lists.instances
        ):
            tool_name = lists.instance_at(tool_name, element) or lists.instances[tool_name]
        if tool_name is None:
            result.unresolved.append(
                Unresolved(
                    kind="dynamic_tool_ref",
                    detail=ast.unparse(element)[:120],
                    file=str(p),
                    line=line,
                )
            )
            continue
        target = element.func if isinstance(element, ast.Call) else element
        ref = _dotted_name(target) if isinstance(target, ast.Attribute) else None
        # A bare name, or an attribute reference to a function (D39); a call keeps the callee
        # name lookup, as a node action does (`toolkit.make_tool()`).
        site = target if isinstance(target, ast.Name) or target is element else None
        if isinstance(site, ast.Attribute):
            ref = None
        _ensure_tool_node(tool_name, funcdefs, result, node_ids, p, line, ref, site)
        result.edges.append(Edge(source=owner_id, target=tool_name, kind=EdgeKind.DELEGATION))


# --------------------------------------------------------------------------- control-flow handoffs


def _link_control_handoffs(
    funcdef: ast.FunctionDef | ast.AsyncFunctionDef,
    source_id: str,
    result: ExtractionResult,
    p: Path,
) -> None:
    """Link control-flow handoffs found in a node/tool body: Command(goto=...) and Send(...).

    Command(goto="agent") is dynamic agent-to-agent routing; Send("worker", ...) is fan-out
    dispatch. Both create a CALL edge from this node to the target node. Non-literal targets are
    surfaced as Unresolved rather than guessed. (Harmless on non-LangGraph bodies, which have no
    Command/Send calls.)
    """
    for node in ast.walk(funcdef):
        if not isinstance(node, ast.Call):
            continue
        name = _last_name(node.func)
        if name == "Command":
            _link_handoff_targets(
                _command_goto(node), node, source_id, result, p, "dynamic_command_goto"
            )
        elif name == "Send":
            _link_handoff_targets(
                [_send_target(node)], node, source_id, result, p, "dynamic_send_target"
            )


def _link_handoff_targets(
    targets: list[str | None],
    call: ast.Call,
    source_id: str,
    result: ExtractionResult,
    p: Path,
    unresolved_kind: str,
) -> None:
    for target in targets:
        if target is None:
            result.unresolved.append(_unresolved(unresolved_kind, call, p))
        else:
            result.edges.append(Edge(source=source_id, target=target, kind=EdgeKind.CALL))


def _command_goto(call: ast.Call) -> list[str | None]:
    """Resolve Command(goto=...) targets: a string literal, START/END, or a list of them."""
    goto = None
    for kw in call.keywords:
        if kw.arg == "goto":
            goto = kw.value
    if goto is None:
        return []  # Command(update=...) with no goto -> no edge
    if isinstance(goto, (ast.List, ast.Tuple)):
        return [_edge_endpoint(element) for element in goto.elts]
    return [_edge_endpoint(goto)]


def _send_target(call: ast.Call) -> str | None:
    """The destination node of Send(node, arg) — first positional arg, or `node=`."""
    if call.args:
        return _edge_endpoint(call.args[0])
    for kw in call.keywords:
        if kw.arg == "node":
            return _edge_endpoint(kw.value)
    return None
