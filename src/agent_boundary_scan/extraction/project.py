"""Project index: resolve imports between the Python files of one scan (roadmap Phase 1, D2).

A directory scan indexes every `.py` file in its tree; a single-file scan indexes the file's own
directory tree. Files are parsed lazily, only when an import actually needs them, and each file is
parsed at most once per scan (the scanned files themselves are parsed through this index too).

Resolution rules, chosen so the analyzer never guesses:
  - relative imports (`from .x import y`) resolve against the importing file's directory;
  - an absolute import first tries the importing file's own directory (how a script's sibling
    modules resolve), then any project file whose dotted path ends with the module name;
  - more than one such file is `ambiguous_import`; a name its project module does not define (after
    following up to `_MAX_HOPS` re-exports, with a cycle guard) is `unresolved_import`;
  - a module that is not part of the project (third-party, stdlib) is silent, as before.

`resolve_name` finds the function def a name refers to (a tool body); `resolve_binding` finds the
module-level binding itself, whatever it is (D35: the variable an imported agent is assigned to),
following re-exports, `import *` included, under the same rules.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

from agent_boundary_scan.extraction.common import PyModule, Symbols, _index_funcdefs, load_module
from agent_boundary_scan.ir import Unresolved

_MAX_HOPS = 5  # re-export chain length (`__init__` re-exporting a submodule's name, and so on)

# `_binding` outcomes other than a hit: the name leads out of the project (silent); the project
# module looked in does not bind it (the caller that followed an import there reports it); or a gap
# was already reported further down the chain.
_OUTSIDE, _MISSING, _REPORTED = "outside", "missing", "reported"


class ProjectIndex:
    def __init__(self, root: Path, files: list[Path]) -> None:
        self.root = root
        self._files = set(files)
        self._modules: dict[Path, PyModule | None] = {}
        self._symbols: dict[Path, Symbols] = {}
        # `from m import *` of each module: (m, level, line)
        self._stars: dict[Path, list[tuple[str, int, int]]] = {}
        self.owner: dict[int, Symbols] = {}  # id(function def) -> its module's symbols
        self.gaps: list[Unresolved] = []  # collected while one file is being extracted
        self._full: dict[str, Path] = {}
        self._by_suffix: dict[str, list[Path]] = defaultdict(list)
        for f in sorted(files):
            parts = _dotted_parts(f.relative_to(root))
            if not parts:
                continue
            self._full[".".join(parts)] = f
            for i in range(len(parts)):
                self._by_suffix[".".join(parts[i:])].append(f)

    # ----------------------------------------------------------------- modules and symbols

    def module(self, path: Path) -> PyModule:
        """Parse a project file once. Raises ValueError for a file that is not valid Python."""
        if path not in self._modules:
            try:
                loaded = load_module(path)
            except ValueError:
                self._modules[path] = None
                raise
            self._modules[path] = PyModule(path=loaded.path, tree=loaded.tree, project=self)
        cached = self._modules[path]
        if cached is None:
            raise ValueError(f"{path}: could not parse Python source")
        return cached

    def symbols(self, path: Path) -> Symbols:
        if path in self._symbols:
            return self._symbols[path]
        try:
            tree = self.module(path).tree
        except (ValueError, OSError):
            tree = ast.Module(body=[], type_ignores=[])  # unreadable import target: no symbols
        sym = _index_funcdefs(tree)
        sym.path, sym.project = path, self
        sym.imports, sym.module_aliases = _imports_of(tree)
        sym.bound, sym.star_import = _top_level_bindings(tree)
        self._stars[path] = [
            (node.module or "", node.level, node.lineno)
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names)
        ]
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.owner[id(node)] = sym
        self._symbols[path] = sym
        return sym

    @property
    def files(self) -> list[Path]:
        return sorted(self._files)

    def import_target(self, sym: Symbols, name: str) -> tuple[Path, str] | None:
        """(project file, name in it) that a `from m import name` binding refers to."""
        if name not in sym.imports:
            return None
        module, level, original, _ = sym.imports[name]
        path = self._lookup(module, sym.path, level)[0]
        return None if path is None else (path, original)

    def alias_module(self, sym: Symbols, alias: str) -> Path | None:
        """The project file an imported module alias (`import pkg.server as s`) refers to."""
        return self._module_for_alias(sym, alias)

    # ----------------------------------------------------------------- name resolution

    def resolve_name(
        self, sym: Symbols, name: str, hops: int = _MAX_HOPS, seen=None, report: bool = False,
        local: bool = True,
    ):
        """The function/tool def that `name` (possibly dotted, e.g. `t.run_shell`) refers to in
        module `sym`, following imports into other project files. None if not resolvable.

        `report`: record why a project import could not be resolved (ambiguous module, or a name
        the module does not bind at all). Only set for tool/node definitions, where the miss hides
        the body we need; an unresolved helper call stays silent, as it always has.
        `local=False`: `sym`'s own definitions were already looked up by scope (D39), so only its
        imports are followed here.
        """
        seen = set() if seen is None else seen
        if (sym.path, name) in seen or hops < 0:
            return None
        seen.add((sym.path, name))
        found = (dict.get(sym, name) or sym.module_value(name)) if local else None
        if found is not None:  # a def, or a module-level `x = factory()` holding one (D39)
            return found

        head, _, rest = name.partition(".")
        if rest:  # `alias.attr...`: alias is an imported module (or a name imported from one)
            target = self._module_for_alias(sym, head, report)
            if target is None:
                return None
            return self.resolve_name(self.symbols(target), rest, hops - 1, seen, report)

        if name not in sym.imports:
            return None
        module, level, original, line = sym.imports[name]
        path = self._find(module, sym.path, level, line, report)
        if path is None:
            return None
        target_sym = self.symbols(path)
        found = self.resolve_name(target_sym, original, hops - 1, seen)
        if (
            found is None
            and report
            and self._find_submodule(module, original, sym.path, level) is None
            and not self._binds(target_sym, original, _MAX_HOPS, set())
        ):
            self._gap(
                "unresolved_import", f"{module}.{original}" if module else original, sym.path, line
            )
        return found

    def resolve_binding(self, sym: Symbols, name: str) -> tuple[Path, str] | None:
        """D35: (project file, name in it) of the module-level binding that `name` (a local name,
        or dotted `mod.attr`) refers to in module `sym`, following `from x import y` re-exports and
        `import *` across up to `_MAX_HOPS` imports, with a cycle guard. Whatever the binding is
        (an agent, a factory call's result): the caller decides.

        None when the name leads out of the project (silent, like `resolve_name`) or cannot be
        followed, which is recorded in `gaps`: a module more than one project file could be is
        `ambiguous_import`; a project module that does not bind the name (a re-export cycle and a
        chain longer than `_MAX_HOPS` included) is `unresolved_import`.
        """
        found = self._binding(sym, name, _MAX_HOPS, set())
        if found == _MISSING:  # the module itself neither binds nor imports the name
            self._gap("unresolved_import", name, sym.path, None)
        return found if isinstance(found, tuple) else None

    def _binding(self, sym: Symbols, name: str, hops: int, seen: set):
        """(file, name) of the binding, or `_OUTSIDE` / `_MISSING` / `_REPORTED`."""
        if sym.path is None:
            return _OUTSIDE
        if (sym.path, name) in seen or hops < 0:
            return _MISSING  # a re-export cycle, or a chain too long to follow: binds nothing
        seen.add((sym.path, name))
        head, _, rest = name.partition(".")
        if rest:
            return self._dotted_binding(sym, head, rest, hops, seen)
        if name in sym.imports:  # followed first: `try: from m import x / except: x = None`
            module, level, original, line = sym.imports[name]
            path = self._locate(module, sym.path, level, line)
            if not isinstance(path, Path):
                return path
            return self._follow(path, original, module, sym.path, line, hops, seen)
        if name in sym.bound:
            return (sym.path, name)
        outcome = _MISSING
        for module, level, line in self._stars.get(sym.path, []):
            path = self._locate(module, sym.path, level, line)
            found = (self._binding(self.symbols(path), name, hops - 1, seen)
                     if isinstance(path, Path) else path)
            if isinstance(found, tuple):
                return found
            if found != _MISSING:  # it may come from outside the project: not provably missing
                outcome = _OUTSIDE
        return outcome

    def _dotted_binding(self, sym: Symbols, head: str, rest: str, hops: int, seen: set):
        if head in sym.module_aliases:  # `import m [as a]`: `a.rest`
            module, level, line = sym.module_aliases[head]
            parts = rest.split(".")
            # `import pkg.sub` with `pkg` a namespace package (no `__init__.py`): try `pkg.sub`.
            for i in range(len(parts)):
                dotted = ".".join([module, *parts[:i]])
                path = self._locate(dotted, sym.path, level, line)
                if isinstance(path, Path):
                    inner = ".".join(parts[i:])
                    return self._follow(path, inner, dotted, sym.path, line, hops, seen)
                if path == _REPORTED:
                    return path
            return _OUTSIDE
        if head in sym.imports:
            module, level, original, line = sym.imports[head]
            sub = self._find_submodule(module, original, sym.path, level)
            if sub is not None:  # `from pkg import m`: `m.rest`
                label = f"{module}.{original}" if module else original
                return self._follow(sub, rest, label, sym.path, line, hops, seen)
            found = self._binding(sym, head, hops, seen)  # an imported object's attribute
            return (found[0], f"{found[1]}.{rest}") if isinstance(found, tuple) else found
        if sym.path.name == "__init__.py":  # `pkg.sub.x` reached through `import pkg`
            sub = self._existing(sym.path.parent, [head])
            if sub is not None:
                return self._follow(sub, rest, head, sym.path, None, hops, seen)
        if head in sym.bound:
            return (sym.path, f"{head}.{rest}")
        return _MISSING

    def _locate(self, module: str, importer: Path, level: int, line):
        """The project file `module` is, `_OUTSIDE`, or `_REPORTED` (ambiguous, gap recorded)."""
        path, ambiguous = self._lookup(module, importer, level)
        if ambiguous:
            self._gap("ambiguous_import", module, importer, line)
            return _REPORTED
        return _OUTSIDE if path is None else path

    def _follow(self, path: Path, inner: str, label: str, importer: Path, line, hops: int,
                seen: set):
        """`inner` looked up in project module `path`, imported by `importer` at `line`."""
        target = self.symbols(path)
        if self._modules.get(path, True) is None:
            # Not valid Python: whether it binds `inner` is unknown, not missing. The caller's
            # attempt to analyze the file then reports why it could not.
            return (path, inner)
        found = self._binding(target, inner, hops - 1, seen)
        if found == _MISSING:
            self._gap("unresolved_import", f"{label}.{inner}" if label else inner, importer, line)
            return _REPORTED
        return found

    def _binds(self, sym: Symbols, name: str, hops: int, seen: set) -> bool:
        """Does module `sym` bind `name` to something real (not only via an import cycle)?

        A class, assignment or other non-function binding counts: the name exists, it is just not
        a tool body we can analyze. A star import or a module outside the project is assumed to.
        """
        if (sym.path, name) in seen or hops < 0:
            return False
        seen.add((sym.path, name))
        if sym.star_import or name in sym.bound:
            return True
        if name not in sym.imports:
            return False
        module, level, original, _ = sym.imports[name]
        path, ambiguous = self._lookup(module, sym.path, level)
        if path is None:
            return True  # outside the project (or ambiguous): not provably missing
        if self._find_submodule(module, original, sym.path, level) is not None:
            return True
        return self._binds(self.symbols(path), original, hops - 1, seen)

    def _module_for_alias(self, sym: Symbols, alias: str, report: bool = False) -> Path | None:
        if alias in sym.module_aliases:
            module, level, line = sym.module_aliases[alias]
            return self._find(module, sym.path, level, line, report)
        if alias in sym.imports:  # `from pkg import submodule`
            module, level, original, _ = sym.imports[alias]
            return self._find_submodule(module, original, sym.path, level)
        if sym.path is not None and sym.path.name == "__init__.py":  # `pkg.sub.f` via `import pkg`
            return self._existing(sym.path.parent, [alias])
        return None

    def _find_submodule(self, module: str, name: str, importer: Path, level: int) -> Path | None:
        dotted = f"{module}.{name}" if module else name
        return self._lookup(dotted, importer, level)[0]

    def _find(self, module: str, importer: Path, level: int, line, report: bool) -> Path | None:
        path, ambiguous = self._lookup(module, importer, level)
        if ambiguous and report:
            self._gap("ambiguous_import", module, importer, line)
        return path

    def _lookup(self, module: str, importer: Path, level: int) -> tuple[Path | None, bool]:
        """(file, ambiguous) for a module name as written in `importer`."""
        parts = module.split(".") if module else []
        if level > 0:
            base = importer.parent
            for _ in range(level - 1):
                base = base.parent
            return self._existing(base, parts), False
        sibling = self._existing(importer.parent, parts)
        if sibling is not None:
            return sibling, False
        candidates = self._by_suffix.get(module, [])
        if len(candidates) > 1:
            candidates = self._narrow(module, candidates)
        if len(candidates) == 1:
            return candidates[0], False
        return None, len(candidates) > 1

    def _narrow(self, module: str, candidates: list[Path]) -> list[Path]:
        """Tie-break files that all end in `module`, the way Python would most plausibly import it.

        1. a file at exactly that path from the scan root;
        2. otherwise only candidates importable as a top-level `module`: the directory holding
           its first component is not itself a package (it can be a sys.path entry);
        3. otherwise prefer a src-layout candidate (`src/<module>`).
        Whatever is still tied is ambiguous and is never guessed.
        """
        exact = self._full.get(module)
        if exact is not None:
            return [exact]
        depth = len(module.split("."))
        roots = [c for c in candidates if not self._is_package_dir(_import_root(c, depth))]
        if len(roots) > 1:
            src = [c for c in roots if _import_root(c, depth).name == "src"]
            if src:
                roots = src
        return roots

    def _is_package_dir(self, directory: Path) -> bool:
        return directory / "__init__.py" in self._files

    def _existing(self, base: Path, parts: list[str]) -> Path | None:
        if not parts:
            init = base / "__init__.py"
            return init if init in self._files else None
        for candidate in (base.joinpath(*parts).with_suffix(".py"),
                          base.joinpath(*parts) / "__init__.py"):
            if candidate in self._files:
                return candidate
        return None

    def _gap(self, kind: str, detail: str, file: Path, line: int | None) -> None:
        gap = Unresolved(kind=kind, detail=detail, file=str(file), line=line)
        if gap not in self.gaps:
            self.gaps.append(gap)


def _import_root(file: Path, depth: int) -> Path:
    """The directory that would have to be on sys.path for `file` to import as a `depth`-part
    module (`src/agents/__init__.py`, depth 1 -> `src`; `a/b/c.py`, depth 2 -> `a`)."""
    directory = file.parent
    for _ in range(depth if file.name == "__init__.py" else depth - 1):
        directory = directory.parent
    return directory


def _dotted_parts(relative: Path) -> list[str]:
    parts = list(relative.parts)
    stem = parts[-1][:-3]  # strip ".py"
    if stem == "__init__":
        return parts[:-1]
    parts[-1] = stem
    return parts


def _imports_of(tree: ast.AST):
    """(imports, module_aliases) of a module.

    imports: local name -> (module, level, original name, line) for `from m import x [as y]`.
    module_aliases: local name -> (module, level, line) for `import a.b [as c]`.
    """
    imports: dict[str, tuple[str, int, str, int]] = {}
    aliases: dict[str, tuple[str, int, int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name != "*":
                    imports.setdefault(
                        a.asname or a.name, (node.module or "", node.level, a.name, node.lineno)
                    )
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    aliases.setdefault(a.asname, (a.name, 0, node.lineno))
                else:  # `import a.b` binds `a`; `a.b.f` is then resolved through the dotted rest
                    top = a.name.split(".")[0]
                    aliases.setdefault(top, (top, 0, node.lineno))
    return imports, aliases


def _top_level_bindings(tree: ast.Module) -> tuple[set[str], bool]:
    """Names a module defines at top level (not via import), and whether it has `import *`."""
    bound: set[str] = set()
    star = False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                bound |= {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            # Imported names are not counted: they are followed through `imports` instead, so a
            # re-export cycle (a imports from b, b from a) is recognized as binding nothing.
            star = star or any(a.name == "*" for a in node.names)
        elif isinstance(node, (ast.If, ast.Try, ast.With)):
            # Conditional definitions (`try: from x import y / except: y = None`) still bind.
            nested = ast.Module(body=_flat_body(node), type_ignores=[])
            inner, inner_star = _top_level_bindings(nested)
            bound |= inner
            star = star or inner_star
    return bound, star


def _flat_body(node: ast.stmt) -> list[ast.stmt]:
    body = list(getattr(node, "body", []))
    body += list(getattr(node, "orelse", []))
    body += list(getattr(node, "finalbody", []))
    for handler in getattr(node, "handlers", []):
        body += list(handler.body)
    return body
