"""Which FastMCP server object a Python MCP tool is registered on (decision D17).

A tool's server key is where its server is created: "<file>:<line>" of the `FastMCP(...)` call.
Tools with the same key are exposed to one client session, so the pipeline analyzes them as one
graph even when they are registered in different files.

The receiver of `@mcp.tool` is followed back to that call through:
  - assignments, in the enclosing functions and at module level;
  - imports from the scan's other files (`from .server import mcp`, `server.mcp`);
  - functions that return the server (`mcp = create_server()`);
  - parameters, by finding the calls that pass the server in (`register_tools(mcp)`).

The result is a set of keys: empty when the server cannot be traced, more than one when the same
registration code runs for several servers. Never guessed.
"""

from __future__ import annotations

import ast
from pathlib import Path

from agent_boundary_scan.extraction.common import PyModule, _dotted_name, _last_name, module_symbols

_MAX_DEPTH = 16  # steps, not hops: each function or import hop takes two or three
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
_NONE: frozenset[str] = frozenset()


class ServerTracer:
    """Traces receivers within one scan. Caches parents, sources and caller searches."""

    def __init__(self) -> None:
        self._parents: dict[int, dict[int, ast.AST]] = {}
        self._text: dict[Path, str] = {}

    def keys(self, module: PyModule, receiver: ast.expr, at: ast.AST) -> frozenset[str]:
        """Server keys of `receiver`, an expression evaluated at node `at`."""
        return self._expr(module, receiver, at, 0)

    # ----------------------------------------------------------------- expressions

    def _expr(self, module: PyModule, expr: ast.expr, at: ast.AST, depth: int) -> frozenset[str]:
        if depth > _MAX_DEPTH:
            return _NONE
        if isinstance(expr, ast.Call):
            if _last_name(expr.func) == "FastMCP":
                return frozenset({f"{module.path}:{expr.lineno}"})
            return self._returned(module, expr, depth + 1)
        if isinstance(expr, ast.Name):
            return self._name(module, expr.id, at, depth + 1)
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            project = module.project
            if project is None:
                return _NONE
            path = project.alias_module(module_symbols(module), expr.value.id)
            other = _load(project, path)
            if other is None:
                return _NONE
            return self._name(other, expr.attr, None, depth + 1)
        return _NONE

    def _name(self, module: PyModule, name: str, at: ast.AST | None, depth: int) -> frozenset[str]:
        if depth > _MAX_DEPTH:
            return _NONE
        for scope in self.enclosing(module, at):
            if name in _parameter_names(scope):
                return self._parameter(module, scope, name, depth + 1)
            values = _assigned(scope.body, name)
            if values:
                return self._union(module, values, depth)
        values = _assigned(module.tree.body, name)
        if values:
            return self._union(module, values, depth)
        project = module.project
        if project is None:
            return _NONE
        target = project.import_target(module_symbols(module), name)
        if target is None:
            return _NONE
        other = _load(project, target[0])
        return _NONE if other is None else self._name(other, target[1], None, depth + 1)

    def _union(self, module: PyModule, values: list[ast.expr], depth: int) -> frozenset[str]:
        out: set[str] = set()
        for value in values:
            out |= self._expr(module, value, value, depth + 1)
        return frozenset(out)

    def _returned(self, module: PyModule, call: ast.Call, depth: int) -> frozenset[str]:
        """Keys of what a called function returns (`mcp = create_server()`)."""
        found = self._function(module, call)
        if found is None:
            return _NONE
        owner, function = found
        returns = [
            node.value for node in _own_nodes(function.body)
            if isinstance(node, ast.Return) and node.value is not None
        ]
        return self._union(owner, returns, depth)

    # ----------------------------------------------------------------- parameters

    def _parameter(self, module: PyModule, function, name: str, depth: int) -> frozenset[str]:
        """Keys of the arguments every call of `function` passes for parameter `name`."""
        if isinstance(function, (ast.Lambda, ast.ClassDef)):
            return _NONE
        positional = [a.arg for a in (*function.args.posonlyargs, *function.args.args)]
        if positional[:1] in (["self"], ["cls"]):
            return _NONE  # a method: the receiver of the call shifts the arguments
        index = positional.index(name) if name in positional else None
        out: set[str] = set()
        for caller, call in self._calls_of(module, function):
            argument = None
            if index is not None and index < len(call.args):
                argument = call.args[index]
                if any(isinstance(a, ast.Starred) for a in call.args[: index + 1]):
                    argument = None
            for keyword in call.keywords:
                if keyword.arg == name:
                    argument = keyword.value
            if argument is not None:
                out |= self._expr(caller, argument, call, depth + 1)
        return frozenset(out)

    def _calls_of(self, module: PyModule, function) -> list[tuple[PyModule, ast.Call]]:
        project = module.project
        if project is None:
            candidates = [module]
        else:
            paths = [p for p in project.files if self._mentions(p, function.name)]
            candidates = [m for m in (_load(project, p) for p in paths) if m is not None]
        out = []
        for caller in candidates:
            for node in ast.walk(caller.tree):
                if not (isinstance(node, ast.Call) and _last_name(node.func) == function.name):
                    continue
                found = self._function(caller, node)
                if found is not None and found[1] is function:
                    out.append((caller, node))
        return out

    def _function(self, module: PyModule, call: ast.Call):
        """(module, def) a call refers to, inside this file or the scan's other files."""
        dotted = _dotted_name(call.func)
        if dotted is None:
            return None
        function = module_symbols(module).get(dotted)
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return None
        project = module.project
        if project is None:
            return module, function
        owner = project.owner.get(id(function))
        other = _load(project, owner.path) if owner is not None else None
        return None if other is None else (other, function)

    # ----------------------------------------------------------------- helpers

    def enclosing(self, module: PyModule, at: ast.AST | None) -> list:
        """Functions enclosing `at`, innermost first."""
        if at is None:
            return []
        parents = self._parents.get(id(module.tree))
        if parents is None:
            parents = {
                id(child): node for node in ast.walk(module.tree)
                for child in ast.iter_child_nodes(node)
            }
            self._parents[id(module.tree)] = parents
        out = []
        node = parents.get(id(at))
        while node is not None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                out.append(node)
            node = parents.get(id(node))
        return out

    def _mentions(self, path: Path, name: str) -> bool:
        if path not in self._text:
            try:
                self._text[path] = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                self._text[path] = ""
        return name in self._text[path]


def _load(project, path: Path | None) -> PyModule | None:
    if path is None:
        return None
    try:
        return project.module(path)
    except (ValueError, OSError):
        return None


def _parameter_names(function) -> set[str]:
    args = function.args
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    names |= {a.arg for a in (args.vararg, args.kwarg) if a is not None}
    return names


def _own_nodes(body: list[ast.stmt]):
    """Nodes of a body, not descending into nested functions or classes."""
    stack = [node for node in reversed(body) if not isinstance(node, _SCOPES)]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(
            child for child in reversed(list(ast.iter_child_nodes(node)))
            if not isinstance(child, _SCOPES)
        )


def _assigned(body: list[ast.stmt], name: str) -> list[ast.expr]:
    """Values assigned to `name` directly in a body (`name = ...`, `name: T = ...`)."""
    out = []
    for node in _own_nodes(body):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ) or (
            isinstance(node, ast.AnnAssign) and node.value is not None
            and isinstance(node.target, ast.Name) and node.target.id == name
        ):
            out.append(node.value)
    return out
