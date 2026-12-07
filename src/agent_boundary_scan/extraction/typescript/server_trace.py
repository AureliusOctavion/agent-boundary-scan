"""Which MCP server object a TypeScript/JavaScript tool is registered on (decision D17).

A tool's server key is where its server is created: "<file>:<line>" of the `new McpServer(...)`.
Tools with the same key are exposed to one client session, so the pipeline analyzes them as one
graph even when they are registered in different files.

The receiver of `server.registerTool(...)` is followed back to that expression through:
  - declarations, in the enclosing scopes and imported from the scan's other files;
  - functions that return the server (`const server = createServer()`);
  - `this.server` assigned in the enclosing class (`this.server = new McpServer(...)`);
  - parameters, by finding the calls that pass the server in (`registerTools(server)`, as the
    official `everything` server does).

The result is a set of keys: empty when the server cannot be traced, more than one when the same
registration code runs for several servers. Never guessed.
"""

from __future__ import annotations

from agent_boundary_scan.extraction.typescript.handler import _callee_function
from agent_boundary_scan.extraction.typescript.source import (
    FUNCTION_TYPES,
    JsModule,
    arguments,
    line_of,
    member_chain,
    parameters,
    text,
    unwrap,
    walk,
)

_MAX_DEPTH = 16  # steps, not hops: each function or import hop takes two or three
_NONE: frozenset[str] = frozenset()


def server_keys(module: JsModule, receiver, depth: int = 0) -> frozenset[str]:
    """Server keys of the expression a tool is registered on."""
    if depth > _MAX_DEPTH or receiver is None:
        return _NONE
    node = unwrap(receiver)
    if node.type == "new_expression":
        constructor = node.child_by_field_name("constructor")
        if constructor is not None and text(constructor).split(".")[-1] == "McpServer":
            return frozenset({f"{module.path}:{line_of(node)}"})
        return _NONE
    if node.type == "call_expression":
        return _returned(module, node, depth + 1)
    if node.type == "identifier":
        return _binding(module, module.lookup(text(node), node), depth + 1)
    if node.type == "member_expression":
        root, parts = member_chain(node)
        if root is not None and root.type == "this" and len(parts) == 1:
            return _field(module, node, parts[0], depth + 1)
        return _binding(module, module.namespace_member(node), depth + 1)
    return _NONE


def _binding(module: JsModule, binding, depth: int) -> frozenset[str]:
    if binding is None:
        return _NONE
    if binding.kind == "value":
        return server_keys(binding.module, binding.node, depth)
    if binding.kind == "param" and binding.node is not None:
        return _parameter(binding.module, binding.node, depth)
    return _NONE


def _returned(module: JsModule, call, depth: int) -> frozenset[str]:
    """Keys of what a called function returns (`const server = createServer()`)."""
    found = _callee_function(module, call)
    if found is None:
        return _NONE
    owner, function = found
    body = function.child_by_field_name("body")
    if body is None:
        return _NONE
    if body.type != "statement_block":  # `() => new McpServer(...)`
        return server_keys(owner, body, depth)
    out: set[str] = set()
    for node in walk(body, FUNCTION_TYPES):
        if node.type == "return_statement" and node.named_children:
            out |= server_keys(owner, node.named_children[0], depth)
    return frozenset(out)


def _field(module: JsModule, node, name: str, depth: int) -> frozenset[str]:
    """`this.server`, from the `this.server = ...` assignments in the enclosing class."""
    cls = node.parent
    while cls is not None and cls.type != "class_body":
        cls = cls.parent
    if cls is None:
        return _NONE
    out: set[str] = set()
    for child in cls.named_children:  # `server = new McpServer(...)` as a class field
        if child.type in ("public_field_definition", "field_definition"):
            key = child.child_by_field_name("name") or child.child_by_field_name("property")
            value = child.child_by_field_name("value")
            if key is not None and text(key) == name and value is not None:
                out |= server_keys(module, value, depth)
    for assignment in walk(cls):
        if assignment.type != "assignment_expression":
            continue
        left = unwrap(assignment.child_by_field_name("left"))
        root, parts = member_chain(left)
        if root is not None and root.type == "this" and parts == [name]:
            out |= server_keys(module, assignment.child_by_field_name("right"), depth)
    return frozenset(out)


def _parameter(module: JsModule, pattern, depth: int) -> frozenset[str]:
    """Keys of the arguments every call of the enclosing function passes for this parameter."""
    function = pattern.parent
    while function is not None and function.type not in FUNCTION_TYPES:
        function = function.parent
    if function is None:
        return _NONE
    index = next(
        (i for i, p in enumerate(parameters(function)) if _contains(p, pattern)), None
    )
    name = _function_name(function)
    if index is None or name is None:
        return _NONE
    out: set[str] = set()
    for caller, call in _calls_of(module, function, name):
        args = arguments(call)
        if index < len(args) and not any(a.type == "spread_element" for a in args[: index + 1]):
            out |= server_keys(caller, args[index], depth + 1)
    return frozenset(out)


def _calls_of(module: JsModule, function, name: str) -> list:
    out = []
    encoded = name.encode()
    for path in module.project.files:
        try:
            if encoded not in path.read_bytes():
                continue
            caller = module.project.module(path)
        except (ValueError, OSError):
            continue
        for node in walk(caller.root):
            if node.type != "call_expression":
                continue
            found = _callee_function(caller, node)
            if found is not None and found[1] == function:
                out.append((caller, node))
    return out


def _function_name(function) -> str | None:
    """`function f`, `const f = () => ...`, or a method `f() {}`."""
    name = function.child_by_field_name("name")
    if name is not None:
        return text(name)
    parent = function.parent
    if parent is not None and parent.type == "variable_declarator":
        declared = parent.child_by_field_name("name")
        return text(declared) if declared is not None and declared.type == "identifier" else None
    return None


def _contains(outer, inner) -> bool:
    return outer.start_byte <= inner.start_byte and inner.end_byte <= outer.end_byte
