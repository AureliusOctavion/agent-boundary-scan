"""TypeScript/JavaScript source loading and name resolution (tree-sitter).

Parses each file at most once per scan and answers the two questions the extractor asks:

  - what does this identifier refer to? (`JsModule.lookup`: lexical scopes, then imports, following
    relative imports and re-exports to other files of the scan);
  - what module function is this call really? (`canonical_name`: `execSync` imported from
    `node:child_process` is `child_process.execSync`; a local `pattern.exec` is not).

tree-sitter is an optional dependency (decision D1); `available()` says whether it is installed and
nothing here imports it before that check. Nothing is ever executed or installed from the scanned
project: `node_modules` and workspace packages are not resolved. tsconfig / jsconfig path aliases
(`@/lib/tools`) are (`tsconfig.py`), to scanned files only; an alias with no scanned file behind
it is not taken for a package.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from agent_boundary_scan.extraction.typescript.tsconfig import PathConfig, find_config

INSTALL_HINT = "pip install 'agent-boundary-scan[ts]'"
TS_SUFFIXES = (".ts", ".tsx", ".mts", ".cts")
JS_SUFFIXES = (".js", ".jsx", ".mjs", ".cjs")
# A hand-written source file is far smaller; anything bigger is a bundle or generated code.
MAX_SOURCE_BYTES = 1_500_000
_MAX_HOPS = 5  # re-export / alias chain length, as for Python imports
# Specifier prefixes that are never npm package names: project code, or a Node `imports` map.
ALIAS_PREFIXES = ("@/", "~/", "#")

FUNCTION_TYPES = frozenset({
    "arrow_function", "function_expression", "function_declaration", "method_definition",
    "generator_function", "generator_function_declaration",
})
_TRANSPARENT = frozenset({
    "parenthesized_expression", "as_expression", "satisfies_expression", "non_null_expression",
    "await_expression", "type_assertion",
    "instantiation_expression",  # `fn<S, U>`: a generic function given type arguments, not called
})
# Subtrees that hold only types: never values, calls or data flow.
TYPE_ONLY = frozenset({"type_annotation", "type_arguments", "type_parameters", "predefined_type"})
# `node:` is stripped first; these spellings are the same API for classification purposes.
_MODULE_ALIASES = {"fs/promises": "fs", "fs-extra": "fs", "graceful-fs": "fs",
                   "child_process/promises": "child_process", "dns/promises": "dns"}


def available() -> bool:
    return all(
        importlib.util.find_spec(name) is not None
        for name in ("tree_sitter", "tree_sitter_typescript", "tree_sitter_javascript")
    )


@cache
def _language(suffix: str):
    import tree_sitter

    if suffix in JS_SUFFIXES:
        import tree_sitter_javascript

        return tree_sitter.Language(tree_sitter_javascript.language())
    import tree_sitter_typescript

    if suffix == ".tsx":
        return tree_sitter.Language(tree_sitter_typescript.language_tsx())
    return tree_sitter.Language(tree_sitter_typescript.language_typescript())


# --------------------------------------------------------------------------- tree helpers


def text(node) -> str:
    return node.text.decode("utf-8", errors="replace")


def line_of(node) -> int:
    return node.start_point[0] + 1


def walk(node, skip: frozenset[str] = TYPE_ONLY) -> Iterator:
    """Pre-order traversal in source order, iterative so deeply nested code cannot overflow."""
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(c for c in reversed(current.named_children) if c.type not in skip)


def unwrap(node):
    """Strip syntax that does not change the value: parens, `as T`, `!`, `satisfies`, `await`,
    and type arguments on a value (`fn<T>`)."""
    while node is not None and node.type in _TRANSPARENT and node.named_children:
        # `<T>x` puts the type first; every other wrapper puts the expression first.
        index = -1 if node.type == "type_assertion" else 0
        node = node.named_children[index]
    return node


def string_value(node) -> str | None:
    """The value of a string literal or a template string without substitutions."""
    if node is None or node.type not in ("string", "template_string"):
        return None
    if any(c.type == "template_substitution" for c in node.named_children):
        return None
    return text(node)[1:-1]


def arguments(call) -> list:
    node = call.child_by_field_name("arguments")
    if node is None or node.type != "arguments":
        return []
    return [c for c in node.named_children if c.type != "comment"]


def member_chain(node) -> tuple[object, list[str]]:
    """Split `a.b["c"].d` into (root expression, ["b", "c", "d"])."""
    parts: list[str] = []
    node = unwrap(node)
    while node is not None and node.type in ("member_expression", "subscript_expression"):
        if node.type == "member_expression":
            prop = node.child_by_field_name("property")
            parts.append(text(prop).lstrip("#"))
        else:
            key = string_value(node.child_by_field_name("index"))
            parts.append(key if key is not None else "[]")
        node = unwrap(node.child_by_field_name("object"))
    return node, list(reversed(parts))


def object_entries(node) -> tuple[dict[str, object], list]:
    """({key: value node}, spread expressions) of an object literal."""
    entries: dict[str, object] = {}
    spreads: list = []
    for child in node.named_children:
        if child.type == "pair":
            key = child.child_by_field_name("key")
            name = string_value(key) if key.type == "string" else text(key)
            entries[name] = child.child_by_field_name("value")
        elif child.type == "shorthand_property_identifier":
            entries[text(child)] = child
        elif child.type == "method_definition":
            entries[text(child.child_by_field_name("name"))] = child
        elif child.type == "spread_element":
            spreads.append(child.named_children[0])
    return entries, spreads


def pattern_names(pattern) -> list[str]:
    """Every name a binding pattern introduces."""
    if pattern is None:
        return []
    if pattern.type in ("identifier", "shorthand_property_identifier_pattern"):
        return [text(pattern)]
    if pattern.type == "pair_pattern":
        return pattern_names(pattern.child_by_field_name("value"))
    if pattern.type in ("assignment_pattern", "object_assignment_pattern"):
        return pattern_names(pattern.child_by_field_name("left"))
    if pattern.type in ("required_parameter", "optional_parameter"):
        return pattern_names(pattern.child_by_field_name("pattern"))
    return [name for child in pattern.named_children if child.type not in TYPE_ONLY
            for name in pattern_names(child)]


def parameters(function) -> list:
    """The binding patterns of a function's parameters (types and TS `this` removed)."""
    single = function.child_by_field_name("parameter")
    if single is not None:
        return [single]
    container = function.child_by_field_name("parameters")
    if container is None:
        return []
    out = []
    for child in container.named_children:
        if child.type == "comment":
            continue
        if child.type in ("required_parameter", "optional_parameter"):
            child = child.child_by_field_name("pattern")
        if child is None or child.type == "this":
            continue
        if child.type == "assignment_pattern":
            child = child.child_by_field_name("left")
        out.append(child)
    return out


# --------------------------------------------------------------------------- bindings


@dataclass(frozen=True)
class Binding:
    """What a name refers to.

    kind: "value" (node = initializer), "function" (node = function), "class", "param" (a
    parameter or otherwise opaque local) or "import" (an external module; `target` = canonical
    dotted name). `module` is the file that holds `node`.
    """

    kind: str
    module: JsModule
    node: object = None
    target: str = ""


@dataclass(frozen=True)
class _Import:
    source: str
    name: str | None  # None = the namespace (`* as x`, require); "default" = the default export


@dataclass
class JsModule:
    path: Path
    root: object
    project: JsProject
    imports: dict[str, _Import] = field(default_factory=dict)
    sources: set[str] = field(default_factory=set)  # every module specifier mentioned
    source_lines: dict[str, int] = field(default_factory=dict)  # specifier -> first line
    exports: dict[str, str] = field(default_factory=dict)  # exported name -> local name
    reexports: dict[str, _Import] = field(default_factory=dict)  # `export {a} from "./b"`
    star_exports: list[str] = field(default_factory=list)
    default_export: object = None
    _scopes: dict[int, dict[str, tuple[str, object]]] = field(default_factory=dict)

    # ----------------------------------------------------------------- indexing

    def index(self) -> None:
        for node in walk(self.root):
            if node.type == "import_statement":
                self._index_import(node)
            elif node.type == "export_statement":
                self._index_export(node)
            elif node.type == "variable_declarator":
                self._index_require(node)
            elif node.type == "call_expression":
                spec = _required_module(node)
                if spec:
                    self._source(spec, node)

    def _source(self, spec: str, node) -> None:
        self.sources.add(spec)
        self.source_lines.setdefault(spec, line_of(node))

    def _index_import(self, node) -> None:
        source = string_value(node.child_by_field_name("source"))
        for child in node.named_children:
            if child.type == "import_require_clause":  # import x = require("y")
                spec = string_value(child.child_by_field_name("source"))
                if spec:
                    self._source(spec, node)
                    self.imports[text(child.named_children[0])] = _Import(spec, None)
            elif child.type == "import_clause" and source:
                for part in child.named_children:
                    if part.type == "identifier":
                        self.imports[text(part)] = _Import(source, "default")
                    elif part.type == "namespace_import":
                        self.imports[text(part.named_children[0])] = _Import(source, None)
                    elif part.type == "named_imports":
                        for spec in part.named_children:
                            if spec.type != "import_specifier":
                                continue
                            name = text(spec.child_by_field_name("name"))
                            alias = spec.child_by_field_name("alias")
                            local = text(alias) if alias is not None else name
                            self.imports[local] = _Import(source, name)
        if source:
            self._source(source, node)

    def _index_require(self, node) -> None:
        value = unwrap(node.child_by_field_name("value"))
        spec = _required_module(value) if value is not None else None
        if not spec:
            return
        name = node.child_by_field_name("name")
        if name.type == "identifier":
            self.imports.setdefault(text(name), _Import(spec, None))
        elif name.type == "object_pattern":
            for child in name.named_children:
                if child.type == "shorthand_property_identifier_pattern":
                    self.imports.setdefault(text(child), _Import(spec, text(child)))
                elif child.type == "pair_pattern":
                    key = text(child.child_by_field_name("key"))
                    for local in pattern_names(child.child_by_field_name("value")):
                        self.imports.setdefault(local, _Import(spec, key))

    def _index_export(self, node) -> None:
        source = string_value(node.child_by_field_name("source"))
        if source:
            self._source(source, node)
        is_default = any(c.type == "default" for c in node.children)
        declaration = node.child_by_field_name("declaration")
        value = node.child_by_field_name("value")
        if is_default:
            self.default_export = declaration if declaration is not None else value
            return
        if declaration is not None:
            for name in _declared_names(declaration):
                self.exports[name] = name
            return
        clause = next((c for c in node.named_children if c.type == "export_clause"), None)
        if clause is None:
            if source and any(c.type == "*" for c in node.children):
                self.star_exports.append(source)
            return
        for spec in clause.named_children:
            if spec.type != "export_specifier":
                continue
            name = text(spec.child_by_field_name("name"))
            alias = spec.child_by_field_name("alias")
            public = text(alias) if alias is not None else name
            if source:
                self.reexports[public] = _Import(source, name)
            else:
                self.exports[public] = name

    # ----------------------------------------------------------------- lookup

    def lookup(self, name: str, at=None, _hops: int = 0) -> Binding | None:
        """The binding of `name` as seen from node `at` (module top level when None)."""
        node = at
        while node is not None:
            if node.type in FUNCTION_TYPES:
                for param in parameters(node):
                    if name in pattern_names(param):
                        return Binding("param", self, param)
            if node.type in ("statement_block", "program", "switch_body"):
                found = self._block(node).get(name)
                if found is not None:
                    return self._binding(*found, _hops)
            if node.type == "for_in_statement" and name in pattern_names(
                node.child_by_field_name("left")
            ):
                return Binding("param", self)
            node = node.parent
        found = self._block(self.root).get(name)
        if found is not None:
            return self._binding(*found, _hops)
        imported = self.imports.get(name)
        if imported is not None:
            return self._follow(imported, _hops)
        return None

    def _binding(self, kind: str, node, hops: int) -> Binding | None:
        if kind == "require":  # carries `hops` so require() re-export cycles terminate
            return None if node is None else self._follow(node, hops)
        return Binding(kind, self, node)

    def _follow(self, imported: _Import, hops: int) -> Binding:
        other = self.project.resolve(self.path, imported.source)
        if other is None and not imported.source.startswith(".") and (
            not self.project.is_alias(self.path, imported.source)
        ):
            base = canonical_module(imported.source)
            whole = imported.name in (None, "default")
            target = base if whole else f"{base}.{imported.name}"
            return Binding("import", self, target=target)
        if other is not None and hops < _MAX_HOPS:
            if imported.name is None:  # `import * as lib from "./lib.js"`
                return Binding("namespace", other)
            found = (
                other.default(hops + 1)
                if imported.name == "default"
                else other.exported(imported.name, hops + 1)
            )
            if found is not None:
                return found
        return Binding("param", self)  # a local name whose definition cannot be seen

    def namespace_member(self, node) -> Binding | None:
        """The export `lib.name` refers to, when `lib` is a namespace import of a scanned file."""
        if node.type != "member_expression":
            return None
        obj = node.child_by_field_name("object")
        if obj.type != "identifier":
            return None
        binding = self.lookup(text(obj), obj)
        if binding is None or binding.kind != "namespace":
            return None
        return binding.module.exported(text(node.child_by_field_name("property")))

    def exported(self, name: str, hops: int = 0) -> Binding | None:
        local = self.exports.get(name)
        if local is not None:
            return self.lookup(local, None, hops)
        if hops >= _MAX_HOPS:
            return None
        if name in self.reexports:
            return self._follow(self.reexports[name], hops + 1)
        for source in self.star_exports:
            other = self.project.resolve(self.path, source)
            if other is not None:
                found = other.exported(name, hops + 1)
                if found is not None:
                    return found
        return None

    def default(self, hops: int = 0) -> Binding | None:
        node = self.default_export
        if node is None:
            return None
        if node.type in FUNCTION_TYPES:
            return Binding("function", self, node)
        if node.type == "identifier":
            return self.lookup(text(node), None, hops)
        return Binding("value", self, node)

    def _block(self, block) -> dict[str, tuple[str, object]]:
        """Names declared directly in one block (computed once per block)."""
        cached = self._scopes.get(block.id)
        if cached is not None:
            return cached
        out: dict[str, tuple[str, object]] = {}
        statements = list(block.named_children)
        if block.type == "switch_body":
            statements = [s for case in statements for s in case.named_children]
        for statement in statements:
            if statement.type == "export_statement":
                statement = statement.child_by_field_name("declaration") or statement
            if statement.type in ("lexical_declaration", "variable_declaration"):
                for declarator in statement.named_children:
                    if declarator.type == "variable_declarator":
                        self._declare(out, declarator)
            elif statement.type in ("function_declaration", "generator_function_declaration"):
                out.setdefault(text(statement.child_by_field_name("name")), ("function", statement))
            elif statement.type in ("class_declaration", "abstract_class_declaration"):
                out.setdefault(text(statement.child_by_field_name("name")), ("class", statement))
            elif statement.type == "enum_declaration":
                out.setdefault(text(statement.child_by_field_name("name")), ("enum", statement))
        self._scopes[block.id] = out
        return out

    def _declare(self, out: dict, declarator) -> None:
        name = declarator.child_by_field_name("name")
        raw = declarator.child_by_field_name("value")
        value = unwrap(raw)
        if value is not None and _required_module(value):
            for local in pattern_names(name):
                out.setdefault(local, ("require", self.imports.get(local)))
        elif name.type == "identifier":
            if value is None:
                out.setdefault(text(name), ("param", None))
            elif value.type in FUNCTION_TYPES:
                out.setdefault(text(name), ("function", value))
            else:
                out.setdefault(text(name), ("value", value))
        else:
            for local in pattern_names(name):
                out.setdefault(local, ("param", declarator))


def _declared_names(declaration) -> list[str]:
    if declaration.type in ("lexical_declaration", "variable_declaration"):
        return [
            name
            for declarator in declaration.named_children
            if declarator.type == "variable_declarator"
            for name in pattern_names(declarator.child_by_field_name("name"))
        ]
    name = declaration.child_by_field_name("name")
    return [text(name)] if name is not None else []


def _required_module(node) -> str | None:
    """The specifier of `require("x")` or `import("x")` (possibly awaited)."""
    node = unwrap(node)
    if node is None or node.type != "call_expression":
        return None
    function = node.child_by_field_name("function")
    if function is None or not (
        function.type == "import" or (function.type == "identifier" and text(function) == "require")
    ):
        return None
    args = arguments(node)
    return string_value(args[0]) if args else None


def canonical_module(specifier: str) -> str:
    specifier = specifier.removeprefix("node:")
    return _MODULE_ALIASES.get(specifier, specifier)


def canonical_name(module: JsModule, callee, _hops: int = 0) -> str:
    """The dotted name of a call target, rewritten through imports and simple aliases.

    A name that refers to something defined in the scanned code is prefixed `local.`, so a local
    `request()` helper or a `fetch` parameter can never match the call table of a module or global.
    """
    root, parts = member_chain(callee)
    if root is None:
        return "local." + ".".join(parts)
    if root.type == "this":
        return ".".join(["this", *parts])
    if root.type == "new_expression":
        constructed = canonical_name(module, root.child_by_field_name("constructor"), _hops)
        return ".".join([constructed, *parts])
    if root.type != "identifier":
        spec = _required_module(root)
        if spec:
            return _join(canonical_module(spec), parts)
        return "local." + ".".join(parts or ["<expr>"])

    name = text(root)
    binding = module.lookup(name, root)
    if binding is None:
        return _join(name, parts)  # a global: fetch, eval, Function, process
    if binding.kind == "import":
        return _join(binding.target, parts)
    if binding.kind == "namespace" and parts:
        found = binding.module.exported(parts[0])
        if found is not None and found.kind == "import":
            return _join(found.target, parts[1:])
    if binding.kind == "value" and _hops < _MAX_HOPS:
        alias = _alias_target(binding.node)
        if alias is not None:
            return _join(canonical_name(binding.module, alias, _hops + 1), parts)
    return _join(f"local.{name}", parts)


def _alias_target(value):
    """The function a variable stands for: `promisify(exec)`, `cp.exec`, `axios.create(..)`."""
    if value.type in ("member_expression", "identifier"):
        return value
    if value.type == "call_expression":
        function = value.child_by_field_name("function")
        _, parts = member_chain(function)
        last = parts[-1] if parts else text(function)
        if last == "promisify" and arguments(value):
            return unwrap(arguments(value)[0])
        if last in ("create", "extend") and function.type == "member_expression":
            return function.child_by_field_name("object")  # a configured axios/got instance
    return None


def _join(base: str, parts: list[str]) -> str:
    name = ".".join([base, *parts])
    return name.replace("fs.promises.", "fs.", 1) if name.startswith("fs.promises.") else name


# --------------------------------------------------------------------------- project


class JsProject:
    """The TypeScript/JavaScript files of one scan; imports never resolve outside them (D2)."""

    def __init__(self, files: list[Path]) -> None:
        self._files = {f.resolve(): f for f in files}
        self._modules: dict[Path, JsModule | None] = {}
        self._configs: dict[Path, PathConfig | None] = {}  # directory -> its tsconfig paths
        self._dir_configs: dict[Path, PathConfig | None] = {}  # importer directory, as given
        self._resolved: dict[tuple[Path, str], Path | None] = {}
        self._roots: dict[object, Path] = {}  # a parsed file's root node -> its path

    @property
    def files(self) -> list[Path]:
        return sorted(self._files.values())

    def module(self, path: Path) -> JsModule:
        """Parse a file once. Raises ValueError if it cannot be read or is implausibly large."""
        key = path.resolve()
        if key not in self._modules:
            self._modules[key] = None
            import tree_sitter

            data = path.read_bytes()
            if len(data) > MAX_SOURCE_BYTES:
                raise ValueError(f"{path}: larger than {MAX_SOURCE_BYTES} bytes (generated code?)")
            tree = tree_sitter.Parser(_language(path.suffix)).parse(data)
            module = JsModule(path=path, root=tree.root_node, project=self)
            self._roots[tree.root_node] = path
            module.index()
            self._modules[key] = module
        cached = self._modules[key]
        if cached is None:
            raise ValueError(f"{path}: could not load TypeScript/JavaScript source")
        return cached

    def path_of(self, node) -> Path | None:
        """The scanned file a syntax node belongs to (None for a node of no file of this scan).
        Extraction follows names across files, so a node in hand may be another module's."""
        root = node
        while root.parent is not None:
            root = root.parent
        return self._roots.get(root)

    def resolve(self, importer: Path, specifier: str) -> JsModule | None:
        """The scanned file a specifier refers to, or None: relative paths, and other specifiers
        through the importer's tsconfig `paths` / `baseUrl` (a package is never a scanned file)."""
        key = (importer.parent, specifier)
        if key not in self._resolved:
            if specifier.startswith("."):
                bases = [importer.parent / specifier]
            else:
                config = self.path_config(importer)
                bases = config.targets(specifier) if config is not None else []
            self._resolved[key] = next(
                (f for base in bases if (f := self._find(base)) is not None), None
            )
        found = self._resolved[key]
        if found is None:
            return None
        try:
            return self.module(found)
        except (ValueError, OSError):
            return None

    def _find(self, base: Path) -> Path | None:
        candidates = [base]
        # TS projects import the compiled name: "./lib.js" is written lib.ts.
        swaps = {".js": (".ts", ".tsx"), ".jsx": (".tsx",), ".mjs": (".mts",), ".cjs": (".cts",)}
        candidates += [base.with_suffix(s) for s in swaps.get(base.suffix, ())]
        every = (*TS_SUFFIXES, *JS_SUFFIXES)
        candidates += [base.parent / (base.name + s) for s in every]
        candidates += [base / ("index" + s) for s in every]
        for candidate in candidates:
            found = self._files.get(candidate.resolve())
            if found is not None:
                return found
        return None

    def path_config(self, importer: Path) -> PathConfig | None:
        """The tsconfig / jsconfig `paths` and `baseUrl` that govern a file."""
        directory = importer.parent
        if directory not in self._dir_configs:
            self._dir_configs[directory] = find_config(directory.resolve(), self._configs)
        return self._dir_configs[directory]

    def is_alias(self, importer: Path, specifier: str) -> bool:
        """Whether a non-relative specifier names project code rather than a package: it matches a
        `paths` pattern of the importer's config, or starts with `@/`, `~/` or `#`."""
        if specifier.startswith(ALIAS_PREFIXES):
            return True
        config = self.path_config(importer)
        return config is not None and config.matches(specifier)
