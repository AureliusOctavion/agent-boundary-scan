"""Scan a TypeScript/JavaScript tool handler: calls, input taint and boundary evidence.

The JavaScript counterpart of `extraction.common._scan_body`: the handler and the functions it
calls (same file, relative imports, `this.` methods) are scanned, and the tool's input is followed
into them to a fixpoint.

Taint state is `{name: clean properties}`. A name in the map carries model input; the set lists the
properties of that object the input schema constrains (D13), so `args.mode` is clean while `args`
and `args.command` are not. When two flows disagree the sets are intersected, so taint only grows
and the fixpoint terminates.

Boundary evidence: a `throw` is a rejection path; `ALLOWED.includes(x)` / `allowed.has(x)` is an
allowlist check only when the input is the value looked up (D15), `command.includes(";")` being a
blocklist over attacker text, and only when it gates a throw: the lookup is in the condition of an
`if` with a branch that throws (D16). A lookup used to filter or search data gates nothing.

"The input" is tracked a second, strict way: it
survives property access, methods on the value and a few pure conversions (`new URL(x).hostname`,
`path.basename(x)`), but not other calls, so a check on `(await fetch(url)).status` is not a check
of the input.

Calls are followed into local and imported functions, `this.` methods, and methods of an object
constructed from a scanned class (`const store = new Store(); store.save(x)`). Not followed: methods
on other receivers, functions passed by reference, and third-party code.
"""

from __future__ import annotations

import re

from agent_boundary_scan.extraction.common import _MAX_INTERPROC_FUNCS
from agent_boundary_scan.extraction.typescript.source import (
    FUNCTION_TYPES,
    TYPE_ONLY,
    Binding,
    JsModule,
    arguments,
    canonical_name,
    line_of,
    member_chain,
    parameters,
    pattern_names,
    string_value,
    text,
    unwrap,
    walk,
)
from agent_boundary_scan.extraction.typescript.zod import Param
from agent_boundary_scan.ir import CallEvidence, Unresolved

Taint = dict[str, frozenset[str]]
# D18 guards of one function: (parameter names checked before use, {object parameter: checked
# properties}).
Guards = tuple[frozenset[str], dict[str, frozenset[str]]]
_NOTHING: frozenset[str] = frozenset()
_NO_GUARDS: Guards = (frozenset(), {})
# Calls whose result can no longer carry injected text.
_SANITIZERS = frozenset({"Number", "parseInt", "parseFloat", "Boolean", "encodeURIComponent",
                         "shell-quote.quote"})
_ALLOWLIST_METHODS = frozenset({"includes", "has"})
_URL_PARTS = frozenset({"hostname", "host", "origin"})
_CALLS = ("call_expression", "new_expression")
# Calls whose result is still "the input" for an allowlist check: they only reshape the value.
_CONVERSIONS = frozenset({
    "URL", "String", "decodeURIComponent", "path.resolve", "path.normalize", "path.join",
    "path.basename", "path.extname", "path.dirname", "fs.realpath", "fs.realpathSync",
})
# Environment variable names that usually hold a secret. Reading ordinary configuration
# (PORT, LOG_LEVEL) is not credential access.
_SECRET_NAME = re.compile(
    r"KEY|TOKEN|SECRET|PASSW|PWD|CREDENTIAL|AUTH|COOKIE|PRIVATE|DSN|DATABASE_URL|CONNECTION",
    re.IGNORECASE,
)


class _Scan:
    def __init__(self, direct: bool = False) -> None:
        self.direct = direct  # strict tracking (the input itself), for allowlist checks
        self.states: dict[tuple, Taint] = {}
        self.functions: dict[tuple, tuple[JsModule, object]] = {}
        self._guards: dict[tuple, Guards] = {}

    def guards(self, key: tuple) -> Guards:
        """D18 guards of a function, for the taint that reaches calls; the strict tracking ignores
        them, so a guard is still seen as a check of the input."""
        if self.direct:
            return _NO_GUARDS
        if key not in self._guards:
            self._guards[key] = _guards(*self.functions[key])
        return self._guards[key]

    def key(self, module: JsModule, function) -> tuple:
        key = (module.path, function.start_byte, function.end_byte)
        self.functions[key] = (module, function)
        return key


def scan_handler(
    module: JsModule,
    function,
    *,
    takes_input: bool,
    params: dict[str, Param] | None,
    gaps: list[Unresolved],
    name: str,
) -> tuple[list[CallEvidence], bool, bool]:
    """(calls, has_rejection, has_allowlist_check) for one tool handler.

    `takes_input`: the handler's first parameter is the model's arguments. `params`: the input
    schema's parameter classes, None when it could not be read (everything is then free text).
    """
    scan, strict = _Scan(), _Scan(direct=True)
    for tracking in (scan, strict):
        root = tracking.key(module, function)
        tracking.states[root] = _seed(function, takes_input, params, tracking.guards(root))
        _propagate_calls(tracking, root)

    calls: list[CallEvidence] = []
    has_rejection = False
    has_allowlist = False
    visited: set[tuple] = set()
    worklist = [root]
    while worklist and len(visited) < _MAX_INTERPROC_FUNCS:
        key = worklist.pop()
        if key in visited:
            continue
        visited.add(key)
        owner, body = scan.functions[key]
        taint = scan.states.get(key, {})
        _propagate_local(owner, body, taint)
        direct = strict.states.get(key, {})
        _propagate_local(owner, body, direct, direct=True)
        for node in walk(body):
            if node.type == "throw_statement":
                has_rejection = True
            elif node.type == "if_statement":
                has_allowlist = has_allowlist or _guards_rejection(owner, node, direct)
            elif node.type in _CALLS:
                evidence = _evidence(owner, node, taint)
                if evidence is not None:
                    calls.append(evidence)
                target = _callee_function(owner, node)
                if target is not None:
                    follow = scan.key(*target)
                    if follow not in visited:
                        worklist.append(follow)
            elif node.type == "member_expression":
                environment = _environment_read(owner, node, taint)
                if environment is not None:
                    calls.append(environment)

    if any(key not in visited for key in worklist):
        # A guard cannot make the tool a boundary (D18): an unchecked input may reach a dangerous
        # call in a helper that was not read. (A schema that constrains every input still does.)
        has_allowlist = False
        gaps.append(
            Unresolved(
                kind="analysis_limit",
                detail=f"{name}: stopped after {_MAX_INTERPROC_FUNCS} helper functions",
                file=str(module.path),
                line=line_of(function),
            )
        )
    return calls, has_rejection, has_allowlist


# --------------------------------------------------------------------------- taint


def _add(taint: Taint, name: str, clean: frozenset[str] = _NOTHING) -> bool:
    """Mark `name` as carrying input. Returns True if the state changed."""
    old = taint.get(name)
    new = clean if old is None else old & clean
    if old == new:
        return False
    taint[name] = new
    return True


def _seed(function, takes_input: bool, params: dict[str, Param] | None, guards: Guards) -> Taint:
    taint: Taint = {}
    declared = parameters(function)
    if not takes_input or not declared:
        return taint
    safe = frozenset(k for k, v in (params or {}).items() if v is not Param.FREE)
    if params is not None and len(safe) == len(params):
        return taint  # every argument is constrained or scalar (the SDK drops unknown keys)
    _bind(taint, declared[0], safe, guards)
    return taint


def _bind(taint: Taint, pattern, clean: frozenset[str], guards: Guards = None) -> bool:
    """Bind the input object (whose `clean` properties are safe) to a parameter pattern.

    `guards` (D18): names checked by an allowlist guard before use are not bound, and properties
    checked on an object parameter (`args.c`) are clean.
    """
    skip, props = guards or _NO_GUARDS
    if pattern.type == "identifier":
        name = text(pattern)
        if name in skip:
            return False
        return _add(taint, name, clean | props.get(name, _NOTHING))
    changed = False
    if pattern.type != "object_pattern":
        for name in pattern_names(pattern):
            if name not in skip:
                changed |= _add(taint, name)
        return changed
    for child in pattern.named_children:
        if child.type == "object_assignment_pattern":
            child = child.child_by_field_name("left")
        if child.type == "pair_pattern":
            key = text(child.child_by_field_name("key")).strip("\"'")
            names = pattern_names(child.child_by_field_name("value"))
        else:
            key = text(child) if child.type == "shorthand_property_identifier_pattern" else None
            names = pattern_names(child)
        if key in clean:
            continue
        for name in names:
            if name not in skip:
                changed |= _add(taint, name)
    return changed


def _is_sanitizer(module: JsModule, node) -> bool:
    if node.type != "call_expression":
        return False
    return canonical_name(module, node.child_by_field_name("function")) in _SANITIZERS


def _refs_tainted(module: JsModule, expr, taint: Taint, direct: bool = False) -> bool:
    """Does `expr` use a tainted value, not counting sanitizer calls and constrained properties?

    With `direct`, the value must still be the input itself: a call result only counts for a method
    on the value or a pure conversion of it (`_CONVERSIONS`).
    """
    if expr is None or not taint:
        return False
    stack = [expr]
    while stack:
        node = stack.pop()
        if node.type in TYPE_ONLY or _is_sanitizer(module, node):
            continue
        if direct and node.type in _CALLS:
            stack.extend(_reshaped(module, node))
            continue
        if node.type in ("identifier", "shorthand_property_identifier"):
            if text(node) in taint:
                return True
            continue
        if node.type in ("member_expression", "subscript_expression"):
            obj = unwrap(node.child_by_field_name("object"))
            if obj.type == "identifier" and text(obj) in taint:
                if node.type == "member_expression":
                    prop = text(node.child_by_field_name("property"))
                else:
                    prop = string_value(node.child_by_field_name("index"))
                if prop is not None and prop in taint[text(obj)]:
                    continue
        stack.extend(node.named_children)
    return False


def _reshaped(module: JsModule, call) -> list:
    """The parts of a call whose value its result still is (strict tracking)."""
    callee = call.child_by_field_name("function") or call.child_by_field_name("constructor")
    if canonical_name(module, callee) in _CONVERSIONS:
        return arguments(call)
    callee = unwrap(callee)
    if callee is None or callee.type != "member_expression":
        return []
    if text(callee.child_by_field_name("property")) in ("parse", "parseAsync"):
        return [*arguments(call), callee.child_by_field_name("object")]
    return [callee.child_by_field_name("object")]


def _alias(expr, taint: Taint) -> str | None:
    """The tainted object `expr` stands for: `args`, `await args`, `Schema.parse(args)`."""
    node = unwrap(expr)
    if node is not None and node.type == "call_expression":
        function = node.child_by_field_name("function")
        args = arguments(node)
        if (
            function.type == "member_expression"
            and len(args) == 1
            and text(function.child_by_field_name("property")) in ("parse", "parseAsync")
        ):
            node = unwrap(args[0])
    if node is not None and node.type == "identifier" and text(node) in taint:
        return text(node)
    return None


def _propagate_local(module: JsModule, function, taint: Taint, direct: bool = False) -> None:
    """Spread taint through one function's assignments, loops and callbacks, to fixpoint."""
    if not taint:
        return
    nodes = list(walk(function))
    changed = True
    while changed:
        changed = False
        for node in nodes:
            if node.type == "variable_declarator":
                value = node.child_by_field_name("value")
                name = node.child_by_field_name("name")
                source = _alias(value, taint)
                if source is not None:
                    changed |= _bind(taint, name, taint[source])
                elif _refs_tainted(module, value, taint, direct):
                    for bound in pattern_names(name):
                        changed |= _add(taint, bound)
            elif node.type in ("assignment_expression", "augmented_assignment_expression"):
                right = node.child_by_field_name("right")
                if not _refs_tainted(module, right, taint, direct):
                    continue
                left = node.child_by_field_name("left")
                if left.type in ("member_expression", "subscript_expression"):
                    root, _ = member_chain(left)
                    if root is not None and root.type == "identifier":
                        changed |= _add(taint, text(root))
                else:
                    for bound in pattern_names(left):
                        changed |= _add(taint, bound)
            elif node.type == "for_in_statement":
                if _refs_tainted(module, node.child_by_field_name("right"), taint, direct):
                    for bound in pattern_names(node.child_by_field_name("left")):
                        changed |= _add(taint, bound)
            elif node.type == "call_expression":
                # `args.files.map((f) => ...)`, `.then((x) => ...)`: elements of a tainted
                # receiver reach the callback's parameters.
                function_node = node.child_by_field_name("function")
                if function_node.type != "member_expression":
                    continue
                receiver = function_node.child_by_field_name("object")
                if not _refs_tainted(module, receiver, taint, direct):
                    continue
                for arg in arguments(node):
                    if arg.type in FUNCTION_TYPES:
                        for param in parameters(arg):
                            for bound in pattern_names(param):
                                changed |= _add(taint, bound)


def _call_arguments(call) -> list:
    node = call.child_by_field_name("arguments")
    if node is not None and node.type == "template_string":
        return [node]  # a tagged template: $`ls ${dir}`
    return arguments(call)


def _call_is_tainted(module: JsModule, call, taint: Taint, direct: bool = False) -> bool:
    return any(_refs_tainted(module, a, taint, direct) for a in _call_arguments(call))


def _propagate_calls(scan: _Scan, root: tuple) -> None:
    """Follow tainted arguments into called functions until no parameter state changes."""
    queue = [root]
    steps = 0
    while queue and steps < _MAX_INTERPROC_FUNCS * 10:
        steps += 1
        key = queue.pop()
        module, function = scan.functions[key]
        taint = scan.states.setdefault(key, {})
        _propagate_local(module, function, taint, scan.direct)
        if not taint:
            continue
        for node in walk(function):
            if node.type not in _CALLS or not _call_is_tainted(module, node, taint, scan.direct):
                continue
            target = _callee_function(module, node)
            if target is None:
                continue
            follow = scan.key(*target)
            known = scan.states.setdefault(follow, {})
            guards = scan.guards(follow)
            if _pass_arguments(module, node, taint, target[1], known, scan.direct, guards):
                queue.append(follow)


def _pass_arguments(
    module: JsModule, call, taint: Taint, target, known: Taint, direct: bool, guards: Guards
) -> bool:
    declared = parameters(target)
    changed = False
    for index, arg in enumerate(arguments(call)):
        if not _refs_tainted(module, arg, taint, direct):
            continue
        if arg.type == "spread_element":
            receivers = declared
        elif index < len(declared):
            receivers = [declared[index]]
        else:
            receivers = [p for p in declared if p.type == "rest_pattern"]
        source = _alias(arg, taint)
        for param in receivers:
            clean = taint[source] if source is not None else _NOTHING
            changed |= _bind(known, param, clean, guards)
    return changed


# --------------------------------------------------------------------------- calls


def _callee_function(module: JsModule, call) -> tuple[JsModule, object] | None:
    """The scanned function a call refers to, if it can be seen."""
    callee = unwrap(
        call.child_by_field_name("function") or call.child_by_field_name("constructor")
    )
    if callee is None:
        return None
    if callee.type == "identifier":
        return _function_of(module.lookup(text(callee), callee))
    if callee.type != "member_expression":
        return None
    root, parts = member_chain(callee)
    if len(parts) != 1 or root is None:
        return None
    if root.type == "this":
        method = _method(call, parts[0])
        return None if method is None else (module, method)
    if root.type == "identifier":
        binding = module.lookup(text(root), root)
        if binding is None:
            return None
        if binding.kind == "namespace":
            return _function_of(binding.module.exported(parts[0]))
        if binding.kind == "value" and binding.node.type == "new_expression":
            return _instance_method(binding, parts[0])
    return None


def _instance_method(instance: Binding, name: str) -> tuple[JsModule, object] | None:
    """`store.save` where `const store = new Store()` and `Store` is a scanned class."""
    constructor = instance.node.child_by_field_name("constructor")
    if constructor is None or constructor.type != "identifier":
        return None
    cls = instance.module.lookup(text(constructor), constructor)
    if cls is None or cls.kind != "class":
        return None
    body = cls.node.child_by_field_name("body")
    method = None if body is None else _member(body, name)
    return None if method is None else (cls.module, method)


def _function_of(binding: Binding | None) -> tuple[JsModule, object] | None:
    if binding is None or binding.kind != "function":
        return None
    return binding.module, binding.node


def _method(node, name: str):
    """The method `name` of the class enclosing `node`."""
    while node is not None and node.type != "class_body":
        node = node.parent
    return None if node is None else _member(node, name)


def _member(class_body, name: str):
    for member in class_body.named_children:
        if member.type == "method_definition":
            if text(member.child_by_field_name("name")).lstrip("#") == name:
                return member
        elif member.type in ("public_field_definition", "field_definition"):
            field = member.child_by_field_name("name") or member.child_by_field_name("property")
            value = member.child_by_field_name("value")
            is_function = value is not None and value.type in FUNCTION_TYPES
            if is_function and field is not None and text(field).lstrip("#") == name:
                return value
    return None


def _evidence(module: JsModule, call, taint: Taint) -> CallEvidence | None:
    callee = call.child_by_field_name("function") or call.child_by_field_name("constructor")
    if callee is None or callee.type == "import":
        return None
    name = canonical_name(module, callee)
    if name == "require":
        return None
    detail = None
    if name in ("fs.open", "fs.openSync"):
        args = arguments(call)
        mode = string_value(args[1]) if len(args) > 1 else None
        detail = f"mode={mode}" if mode is not None else None
    return CallEvidence(
        qualified_name=name,
        line=line_of(call),
        detail=detail,
        tainted=_call_is_tainted(module, call, taint),
    )


def _guards_rejection(module: JsModule, statement, taint: Taint) -> bool:
    """D16: `if (<input looked up in an allowlist>) ... throw` in either branch."""
    branches = (
        statement.child_by_field_name("consequence"),
        statement.child_by_field_name("alternative"),
    )
    if not any(branch is not None and _throws(branch) for branch in branches):
        return False
    condition = statement.child_by_field_name("condition")
    return any(
        node.type == "call_expression" and _is_allowlist_check(module, node, taint)
        for node in walk(condition)
    )


def _guards(module: JsModule, function) -> Guards:
    """D18: what an allowlist guard directly in this function's body checks before any other use
    of it: a parameter (`if (!ALLOWED.has(page)) throw`, also destructured) or a property of an
    object parameter (`args.c`). A host check on where a URL points (`new URL(url).hostname`)
    counts as checking `url`. A guard elsewhere (nested, after a use, in a separate validator
    function) checks nothing for the taint that reaches this function's calls."""
    body = function.child_by_field_name("body")
    declared = parameters(function)
    if body is None or body.type != "statement_block" or not declared:
        return _NO_GUARDS
    names = {name for pattern in declared for name in pattern_names(pattern)}
    objects = {text(p) for p in declared if p.type == "identifier"}
    direct: Taint = {}
    for pattern in declared:
        _bind(direct, pattern, _NOTHING)
    _propagate_local(module, function, direct, direct=True)
    used: set[str] = set()
    skip: set[str] = set()
    props: dict[str, set[str]] = {}
    for statement in body.named_children:
        if statement.type == "if_statement" and _guards_rejection(module, statement, direct):
            for call in walk(statement.child_by_field_name("condition")):
                if call.type != "call_expression" or not _is_allowlist_check(module, call, direct):
                    continue
                found = _checked(unwrap(arguments(call)[0]), names, objects)
                if found is None or found[0] in used:
                    continue
                name, prop = found
                if prop is None:
                    skip.add(name)
                else:
                    props.setdefault(name, set()).add(prop)
        used |= {text(n) for n in walk(statement) if n.type == "identifier"}
    return frozenset(skip), {k: frozenset(v) for k, v in props.items()}


def _checked(value, names: set[str], objects: set[str]) -> tuple[str, str | None] | None:
    """(parameter, property or None) a looked-up value is exactly."""
    if value.type == "identifier" and text(value) in names:
        return text(value), None
    if value.type != "member_expression":
        return None
    obj = unwrap(value.child_by_field_name("object"))
    prop = text(value.child_by_field_name("property"))
    if obj.type == "identifier" and text(obj) in objects:
        return text(obj), prop
    if prop in _URL_PARTS and obj.type == "new_expression":
        constructor = obj.child_by_field_name("constructor")
        args = arguments(obj)
        if constructor is not None and text(constructor) == "URL" and len(args) == 1:
            return _checked(unwrap(args[0]), names, objects)
    return None


def _throws(branch) -> bool:
    """A throw that runs as part of the branch (not one inside a function defined there)."""
    return any(n.type == "throw_statement" for n in walk(branch, TYPE_ONLY | FUNCTION_TYPES))


def _is_allowlist_check(module: JsModule, call, taint: Taint) -> bool:
    function = call.child_by_field_name("function")
    if function is None or function.type != "member_expression":
        return False
    if text(function.child_by_field_name("property")) not in _ALLOWLIST_METHODS:
        return False
    args = arguments(call)
    receiver = unwrap(function.child_by_field_name("object"))
    if len(args) != 1 or receiver.type in ("string", "template_string"):
        return False
    looked_up = _refs_tainted(module, args[0], taint, direct=True)
    return looked_up and not _refs_tainted(module, receiver, taint)


# --------------------------------------------------------------------------- environment


def _environment_read(module: JsModule, node, taint: Taint) -> CallEvidence | None:
    """`process.env` use that exposes a secret: a secret-looking variable, a caller-chosen one, or
    the whole environment. Passing the environment to a child process (`env: ...`) is not a read."""
    if node.type != "member_expression":
        return None
    root, parts = member_chain(node)
    if parts != ["env"] or root is None or root.type != "identifier" or text(root) != "process":
        return None
    parent = node.parent
    detail = "[whole environment]"
    tainted = False
    if parent.type in ("member_expression", "subscript_expression") and (
        parent.child_by_field_name("object") == node
    ):
        outer = parent.parent
        if outer.type == "assignment_expression" and outer.child_by_field_name("left") == parent:
            return None  # setting a variable
        if parent.type == "member_expression":
            detail = text(parent.child_by_field_name("property"))
            if not _SECRET_NAME.search(detail):
                return None
        else:
            index = parent.child_by_field_name("index")
            literal = string_value(index)
            if literal is not None and not _SECRET_NAME.search(literal):
                return None
            detail = literal if literal is not None else "[computed name]"
            tainted = _refs_tainted(module, index, taint)
    elif parent.type == "variable_declarator" and (
        parent.child_by_field_name("name").type == "object_pattern"
    ):
        names = pattern_names(parent.child_by_field_name("name"))
        secrets = [n for n in names if _SECRET_NAME.search(n)]
        if not secrets:
            return None
        detail = secrets[0]
    elif _is_child_environment(node):
        return None
    return CallEvidence(
        qualified_name="process.env", line=line_of(node), detail=detail, tainted=tainted
    )


def _is_child_environment(node) -> bool:
    for _ in range(3):  # `env: process.env`, `env: { ...process.env, A: "1" }`
        node = node.parent
        if node is None:
            return False
        if node.type == "pair" and text(node.child_by_field_name("key")) == "env":
            return True
    return False
