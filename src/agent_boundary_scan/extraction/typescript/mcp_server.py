"""TypeScript/JavaScript MCP server parser.

Verified against the published packages (source read, not executed): @modelcontextprotocol/sdk
1.32.2 and @modelcontextprotocol/server 2.4.0.

Resolved registrations, in a file that imports `@modelcontextprotocol/...`:
  - `server.registerTool(name, config, handler)` (both SDK lines);
  - `server.tool(name, [description], [paramsSchema], [annotations], handler)` (1.x).
Name, config, schema and handler may be inline or constants, including imported ones. Handlers may
be arrows, functions, named or imported functions, `this.method`, or a wrapper call around one.

Tools become IR TOOL nodes with `origin="mcp"`, so they are wired through the same synthetic
client hub as manifest and FastMCP tools. Each records the server it is registered on
(server_trace.py, D17); tools of one server are analyzed together, whichever file registers them.

Surfaced as Unresolved, never skipped silently: the low-level `setRequestHandler` form, task tools,
runtime-computed names, handlers that cannot be found, a registration in a file that does not
import the SDK, and syntax errors. Resources and prompts are out of scope.
"""

from __future__ import annotations

from pathlib import Path

from agent_boundary_scan.extraction.typescript.handler import _method, scan_handler
from agent_boundary_scan.extraction.typescript.server_trace import server_keys
from agent_boundary_scan.extraction.typescript.source import (
    FUNCTION_TYPES,
    JsModule,
    JsProject,
    arguments,
    line_of,
    member_chain,
    object_entries,
    string_value,
    text,
    unwrap,
    walk,
)
from agent_boundary_scan.extraction.typescript.zod import (
    constrains_every_input,
    constrains_some_input,
    schema_params,
)
from agent_boundary_scan.ir import (
    ExtractionResult,
    Language,
    Node,
    NodeKind,
    Provenance,
    Unresolved,
)

_SDK_PREFIX = "@modelcontextprotocol/"
# A file mentioning none of these cannot register a tool, so it is not even parsed.
_MARKERS = (b"registerTool", b".tool(", b"setRequestHandler")
_ANNOTATION_KEYS = frozenset({"title", "readOnlyHint", "destructiveHint", "idempotentHint",
                              "openWorldHint"})
_MAX_DEPTH = 8


def parse_javascript_source(path: str | Path, project: JsProject | None = None) -> ExtractionResult:
    """Parse one TS/JS file. Raises ValueError if it cannot be loaded."""
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise ValueError(f"{p}: cannot read: {exc.strerror or exc}") from exc
    result = ExtractionResult()
    if not any(marker in data for marker in _MARKERS):
        return result
    project = project or JsProject(sorted(f for f in p.parent.rglob("*") if f.is_file()))
    module = project.module(p)

    gated = any(source.startswith(_SDK_PREFIX) for source in module.sources)
    seen: set[tuple[str | None, str]] = set()  # (server, name): one name per server
    for node in walk(module.root):
        if node.type != "call_expression":
            continue
        function = node.child_by_field_name("function")
        if function is None or function.type != "member_expression":
            continue
        method = text(function.child_by_field_name("property"))
        if not gated:
            if method == "registerTool" and len(arguments(node)) == 3:
                result.unresolved.append(_gap("ungated_tool_registration", node, p))
            continue
        if method == "registerTool":
            _register(module, node, result, seen, config_style=True)
        elif method == "tool" and _is_server(module, function.child_by_field_name("object")):
            _register(module, node, result, seen, config_style=False)
        elif method == "registerToolTask":
            result.unresolved.append(_gap("unsupported_registration", node, p))
        elif method == "setRequestHandler" and _handles_tool_calls(arguments(node)):
            result.unresolved.append(_gap("low_level_handler", node, p))

    if gated and module.root.has_error:
        broken = next(
            (n for n in walk(module.root, frozenset()) if n.type == "ERROR" or n.is_missing),
            module.root,
        )
        result.unresolved.append(
            Unresolved(
                kind="parse_error",
                detail="syntax the parser could not read; tools near it may be missing",
                file=str(p),
                line=line_of(broken),
            )
        )
    return result


def _gap(kind: str, node, path: Path, detail: str | None = None) -> Unresolved:
    summary = detail or " ".join(text(node).split())[:120]
    return Unresolved(kind=kind, detail=summary, file=str(path), line=line_of(node))


def _is_server(module: JsModule, receiver) -> bool:
    """Is the receiver of `.tool(...)` an MCP server? (`.tool` alone is a common method name.)"""
    receiver = unwrap(receiver)
    root, parts = member_chain(receiver)
    last = parts[-1] if parts else (text(root) if root is not None else "")
    if "server" in last.lower() or "mcp" in last.lower():
        return True
    if receiver.type != "identifier":
        return False
    binding = module.lookup(text(receiver), receiver)
    if binding is None or binding.node is None:
        return False
    if binding.kind == "value" and binding.node.type == "new_expression":
        return "McpServer" in text(binding.node.child_by_field_name("constructor"))
    parent = binding.node.parent
    if binding.kind == "param" and parent is not None:
        annotation = parent.child_by_field_name("type")
        return annotation is not None and "McpServer" in text(annotation)
    return False


def _handles_tool_calls(args: list) -> bool:
    if not args:
        return False
    first = unwrap(args[0])
    return string_value(first) == "tools/call" or text(first).endswith("CallToolRequestSchema")


# --------------------------------------------------------------------------- constant resolution


def _value(module: JsModule, node, depth: int = 0) -> tuple[JsModule, object]:
    """Follow identifiers and `const.member` to the expression they name."""
    node = unwrap(node)
    while node is not None and depth < _MAX_DEPTH:
        depth += 1
        if node.type in ("identifier", "shorthand_property_identifier"):
            binding = module.lookup(text(node), node)
            if binding is None or binding.kind not in ("value", "function"):
                break
            module, node = binding.module, unwrap(binding.node)
        elif node.type == "member_expression":
            exported = module.namespace_member(node)
            if exported is not None:
                if exported.kind not in ("value", "function"):
                    break
                module, node = exported.module, unwrap(exported.node)
                continue
            owner, obj = _value(module, node.child_by_field_name("object"), depth)
            if obj is None or obj.type != "object":
                break
            entry = object_entries(obj)[0].get(text(node.child_by_field_name("property")))
            if entry is None:
                break
            module, node = owner, unwrap(entry)
        else:
            break
    return module, node


def _string(module: JsModule, node, depth: int = 0) -> str | None:
    """A statically known string: literal, constant, enum-like member, or a `+` of them."""
    if node is None or depth >= _MAX_DEPTH:
        return None
    module, node = _value(module, node)
    literal = string_value(node)
    if literal is not None:
        return literal
    if node.type == "binary_expression" and any(c.type == "+" for c in node.children):
        left = _string(module, node.child_by_field_name("left"), depth + 1)
        right = _string(module, node.child_by_field_name("right"), depth + 1)
        return None if left is None or right is None else left + right
    return None


def _annotations(module: JsModule, node) -> dict[str, bool]:
    if node is None:
        return {}
    module, node = _value(module, node)
    if node.type != "object":
        return {}
    out: dict[str, bool] = {}
    for key, value in object_entries(node)[0].items():
        value = unwrap(value)
        if key in _ANNOTATION_KEYS and value.type in ("true", "false"):
            out[key] = value.type == "true"
    return out


# --------------------------------------------------------------------------- registration


def _register(
    module: JsModule,
    call,
    result: ExtractionResult,
    seen: set[tuple[str | None, str]],
    *,
    config_style: bool,
) -> None:
    p = module.path
    args = arguments(call)
    if len(args) < (3 if config_style else 2):
        result.unresolved.append(_gap("unsupported_registration", call, p))
        return
    name = _string(module, args[0])
    if name is None:
        result.unresolved.append(_gap("dynamic_tool_name", call, p))
        return
    keys = server_keys(module, call.child_by_field_name("function").child_by_field_name("object"))
    server = next(iter(keys)) if len(keys) == 1 else None
    if (server, name) in seen:
        result.unresolved.append(_gap("duplicate_tool_name", call, p, name))
        return
    seen.add((server, name))
    if server is None:
        detail = (
            f"{name}: registered on {len(keys)} different servers"
            if keys
            else f"{name}: the server object it is registered on could not be traced"
        )
        result.unresolved.append(_gap("server_not_traced", call, p, detail))

    if config_style:
        description, annotations, schema, takes_input = _from_config(module, args[1], result, call)
    else:
        description, annotations, schema, takes_input = _from_positional(module, args[1:-1])
    params = None
    if schema is not None:
        params = schema_params(schema[0], schema[1])

    owner, handler = _handler(module, args[-1])
    calls, has_rejection, has_allowlist = [], False, False
    complete = False  # every function the handler reaches was scanned
    file, line = str(p), line_of(call)
    if handler is None:
        detail = f"{name}: {text(args[-1])[:80]}"
        result.unresolved.append(_gap("unresolved_handler", call, p, detail))
    else:
        before = len(result.unresolved)
        calls, has_rejection, has_allowlist = scan_handler(
            owner,
            handler,
            takes_input=takes_input,
            params=params,
            gaps=result.unresolved,
            name=name,
        )
        complete = not any(g.kind == "analysis_limit" for g in result.unresolved[before:])
        if owner.path.resolve() != p.resolve():
            file, line = str(owner.path), line_of(handler)
    # D13: the SDK validates arguments against the schema and rejects before the handler runs, so a
    # constrained parameter is a guard on that parameter. A schema with no free text makes the tool
    # a boundary by itself. With free parameters too, it is one only if the handler was scanned in
    # full and none of them reaches a dangerous call (relaxed under D18; the boundary rule checks
    # `injectable`).
    if takes_input and (
        constrains_every_input(params) or (complete and constrains_some_input(params))
    ):
        has_allowlist = has_rejection = True

    result.nodes.append(
        Node(
            id=name,
            kind=NodeKind.TOOL,
            name=name,
            description=description,
            provenance=Provenance(origin="mcp", file=file, line=line),
            language=Language.JAVASCRIPT,
            server=server,
            mcp_annotations=annotations,
            detected_calls=calls,
            has_rejection=has_rejection,
            has_allowlist_check=has_allowlist,
        )
    )


def _from_config(module: JsModule, node, result: ExtractionResult, call):
    """(description, annotations, schema, takes_input) of a `registerTool` config object."""
    owner, config = _value(module, node)
    if config is None or config.type != "object":
        result.unresolved.append(_gap("dynamic_tool_config", call, module.path))
        return None, {}, None, True  # assume it takes unconstrained input
    entries, spreads = object_entries(config)
    description = _string(owner, entries.get("description"))
    annotations = _annotations(owner, entries.get("annotations"))
    node = entries.get("inputSchema")
    if node is None:
        if not spreads:
            return description, annotations, None, False  # the handler receives only context
        result.unresolved.append(_gap("dynamic_tool_config", call, module.path))
        return description, annotations, None, True
    return description, annotations, (owner, node), True


def _from_positional(module: JsModule, middle: list):
    """(description, annotations, schema, takes_input) of the 1.x `tool()` overloads."""
    description = None
    annotations: dict[str, bool] = {}
    schema = None
    rest = list(middle)
    if rest and _string(module, rest[0]) is not None:
        description = _string(module, rest.pop(0))
    for index, node in enumerate(rest):
        owner, value = _value(module, node)
        keys = set(object_entries(value)[0]) if value.type == "object" else None
        hinted = bool(keys) and (index > 0 or any(k.endswith("Hint") for k in keys))
        if hinted and keys <= _ANNOTATION_KEYS:
            annotations = _annotations(owner, value)
        else:
            schema = (module, node)
    return description, annotations, schema, schema is not None


def _handler(module: JsModule, node, depth: int = 0) -> tuple[JsModule, object | None]:
    node = unwrap(node)
    if node.type in FUNCTION_TYPES:
        return module, node
    if node.type == "identifier":
        binding = module.lookup(text(node), node)
        if binding is not None and binding.kind == "function":
            return binding.module, binding.node
        if binding is not None and binding.kind == "value" and depth < _MAX_DEPTH:
            return _handler(binding.module, binding.node, depth + 1)
    elif node.type == "member_expression":
        root, parts = member_chain(node)
        if root is not None and root.type == "this" and len(parts) == 1:
            return module, _method(node, parts[0])
        found = module.namespace_member(node)
        if found is not None and found.kind == "function":
            return found.module, found.node
    elif node.type == "call_expression" and depth < _MAX_DEPTH:
        function = node.child_by_field_name("function")
        if function.type == "member_expression" and (
            text(function.child_by_field_name("property")) == "bind"
        ):
            return _handler(module, function.child_by_field_name("object"), depth + 1)
        # A wrapper such as `withErrorHandling(async (args) => ...)`: analyze the wrapped function.
        for arg in arguments(node):
            owner, found = _handler(module, arg, depth + 1)
            if found is not None:
                return owner, found
    return module, None
