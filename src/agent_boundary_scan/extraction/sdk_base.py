"""Shared base for the parsers of code calling a model SDK directly (roadmap Phase 5).

`sdk_runners` (an SDK's own tool runner, D28) and `raw_loops` (a hand-rolled loop around a raw
`create` call, D30) read the same things: a variable's value where a call reads it, a class of the
scanned code (also imported from another file of the scan) and its inherited methods, and whether a
name comes from outside the scanned code. Those helpers live here so neither parser imports the
other's internals.
"""

from __future__ import annotations

import ast

from agent_boundary_scan.extraction.common import (
    FrameworkNames,
    PyModule,
    _index_list_vars,
    _last_name,
    _module_framework_names,
    _own_walk,
    module_symbols,
)
from agent_boundary_scan.ir import ExtractionResult, Node, NodeKind, Provenance, Unresolved

_MAX_HOPS = 4
_FuncDef = ast.FunctionDef | ast.AsyncFunctionDef


class SdkParser:
    origin = "sdk"

    def __init__(self, module: PyModule) -> None:
        self.module = module
        self.path = module.path
        self.result = ExtractionResult()
        self.node_ids: set[str] = set()
        self.agent_ids: set[str] = set()
        self.funcdefs = module_symbols(module)
        self.lists = _index_list_vars(module.tree)
        self.parents = {
            child: parent
            for parent in ast.walk(module.tree)
            for child in ast.iter_child_nodes(parent)
        }
        self.classes = {n.name: n for n in ast.walk(module.tree) if isinstance(n, ast.ClassDef)}

    def _names(self, canonical, funcdefs=None) -> FrameworkNames:
        """SDK callables `canonical` as this module (or the one `funcdefs` indexes) names them,
        import aliases included (`common.framework_names`)."""
        return _module_framework_names(funcdefs if funcdefs is not None else self.funcdefs,
                                       canonical)

    def _sdk_name(self, func: ast.expr, canonical) -> str | None:
        """The callee's name: the canonical one when it names one of `canonical` through the
        imports, else its last name unless that is a canonical name it does not mean
        (`from m import other as beta_tool`)."""
        names = self._names(canonical)
        found = names.match(func)
        if found is not None:
            return found
        last = _last_name(func)
        return None if last in names.canonical else last

    def _enclosing(self, node: ast.AST) -> list[_FuncDef]:
        """Functions around `node`, innermost first."""
        out = []
        parent = self.parents.get(node)
        while parent is not None:
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append(parent)
            parent = self.parents.get(parent)
        return out

    def _bindable(self, value: ast.expr) -> bool:
        """A value `_bound` returns (others are read as a reference)."""
        return isinstance(value, (ast.Call, ast.Dict))

    def _bound(self, name: str, at: ast.AST) -> ast.expr | str | None:
        """The value (see `_bindable`) a variable holds where `at` reads it: assigned in the
        innermost function around `at` that assigns it, else at module level. "ambiguous" when
        that scope assigns it different values; None when it holds no such value (e.g. it names a
        function)."""
        for body in [f.body for f in self._enclosing(at)] + [self.module.tree.body]:
            values = []
            for node in _own_walk(body):
                if isinstance(node, ast.Assign):
                    targets, value = node.targets, node.value
                elif isinstance(node, ast.AnnAssign) and node.value is not None:
                    targets, value = [node.target], node.value
                elif isinstance(node, ast.withitem) and node.optional_vars is not None:
                    targets, value = [node.optional_vars], node.context_expr
                else:
                    continue
                if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                    values.append(value)
            if not values:
                continue
            distinct = {ast.dump(v) for v in values}
            if len(distinct) > 1:
                return "ambiguous"
            value = values[0]
            while isinstance(value, ast.Await):
                value = value.value
            if self._bindable(value):
                return value
            return None  # another kind of value: read as a reference
        return None

    def _named(self, tool_id: str, name: str | None, at: ast.AST) -> str:
        """A tool without a body to scan; `name` (default: the id) is what classification reads.
        One node per id: the same SDK tool or class used by several agents is shared."""
        if tool_id in self.agent_ids:
            tool_id = f"{tool_id}@{getattr(at, 'lineno', 0)}"
        if tool_id not in self.node_ids:
            self.node_ids.add(tool_id)
            self.result.nodes.append(Node(
                id=tool_id, kind=NodeKind.TOOL, name=name or tool_id,
                provenance=Provenance(origin=self.origin, file=str(self.path),
                                      line=getattr(at, "lineno", None)),
            ))
        return tool_id

    def _class_def(self, module: PyModule, name: str) -> tuple[PyModule, ast.ClassDef] | None:
        """A class defined in `module`, or imported into it from a file of the scan."""
        classes = self.classes if module is self.module else {
            n.name: n for n in ast.walk(module.tree) if isinstance(n, ast.ClassDef)
        }
        if name in classes:
            return module, classes[name]
        project = module.project
        if project is None:
            return None
        target = project.import_target(project.symbols(module.path), name)
        if target is None:
            return None
        other = project.module(target[0])
        for node in ast.walk(other.tree):
            if isinstance(node, ast.ClassDef) and node.name == target[1]:
                return other, node
        return None

    def _method(self, module: PyModule, classdef: ast.ClassDef, name: str,
                hops: int) -> tuple[PyModule, _FuncDef | None]:
        """A method of the class, or inherited from a class of the scanned code."""
        for m in classdef.body:
            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == name:
                return module, m
        if hops < _MAX_HOPS:
            for base in classdef.bases:
                found = self._class_def(module, _last_name(base) or "")
                if found is not None:
                    owner, method = self._method(found[0], found[1], name, hops + 1)
                    if method is not None:
                        return owner, method
        return module, None

    def _is_external(self, expr: ast.expr) -> bool:
        """A name imported from outside the scanned code (not defined in it)."""
        root = expr
        while isinstance(root, ast.Attribute):
            root = root.value
        if not isinstance(root, ast.Name):
            return False
        if dict.get(self.funcdefs, root.id) is not None or root.id in self.classes:
            return False
        project = self.module.project
        if project is not None:
            if root.id in self.funcdefs.imports:
                return project.import_target(self.funcdefs, root.id) is None
            if root.id in self.funcdefs.module_aliases:
                return project.alias_module(self.funcdefs, root.id) is None
        return _imported(self.module.tree, root.id)

    def _gap(self, kind: str, detail: str, at: ast.AST) -> None:
        self.result.unresolved.append(Unresolved(
            kind=kind, detail=detail, file=str(self.path), line=getattr(at, "lineno", None)
        ))


def _imported(tree: ast.AST, name: str) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if bound == name:
                    return True
    return False
