"""Which parameters of a zod input schema actually constrain what the model can send.

The MCP SDK validates tool arguments against `inputSchema` before the handler runs and rejects
anything else (verified in @modelcontextprotocol/sdk 1.32.2 and @modelcontextprotocol/server
2.4.0, `validateToolInput`). So a constrained parameter is not attacker-chosen text.

Each parameter is one of (decisions D4, D13, D14):

  CONSTRAINED - z.enum / z.nativeEnum / z.literal, or a string with an anchored `.regex(/^..$/)`
  SCALAR      - number or boolean: cannot carry injected text, but is not an allowlist
  FREE        - anything else, including everything this module does not recognize

Unknown always means FREE: mistaking a loose schema for a tight one would hide a real path.
"""

from __future__ import annotations

from enum import Enum

from agent_boundary_scan.extraction.typescript.source import (
    JsModule,
    arguments,
    member_chain,
    object_entries,
    string_value,
    text,
    unwrap,
)

_MAX_DEPTH = 8
_SCALAR_BASES = frozenset({"number", "boolean", "int", "int32", "uint32", "float32", "float64",
                           "bigint", "coerce.number", "coerce.boolean", "coerce.bigint"})
_STRING_BASES = frozenset({"string", "coerce.string"})
_ENUM_BASES = frozenset({"enum", "nativeEnum", "literal"})
_OBJECT_BASES = frozenset({"object", "strictObject"})
# Chained methods that narrow or annotate a schema without letting other values through.
_KEEPING = frozenset({
    "optional", "nullable", "nullish", "default", "prefault", "describe", "meta", "brand",
    "readonly", "min", "max", "length", "int", "positive", "negative", "nonnegative",
    "nonpositive", "gt", "gte", "lt", "lte", "finite", "safe", "multipleOf", "step", "trim",
    "toLowerCase", "toUpperCase", "nonempty", "array", "strict", "catch", "refine",
    "superRefine",
})
# Pattern bodies that accept (almost) any string even though they are anchored.
_MATCH_ANYTHING = frozenset({"", ".*", ".+", "(.*)", "(.+)", "[\\s\\S]*", "[\\s\\S]+", "[^]*",
                             "[^]+", ".*?", ".+?"})


class Param(Enum):
    CONSTRAINED = "constrained"
    SCALAR = "scalar"
    FREE = "free"


def schema_params(module: JsModule, node, depth: int = 0) -> dict[str, Param] | None:
    """{parameter: class} of an input schema, or None when the schema cannot be read statically.

    Accepts a raw shape (`{a: z.string()}`), `z.object({...})`, a const holding either (possibly
    imported) and `Schema.shape`.
    """
    resolved = _resolve(module, node, depth)
    if resolved is None:
        return None
    module, node, depth = resolved
    if node.type == "object":
        return _shape(module, node, depth)
    root, parts = member_chain(node)
    if parts and parts[-1] == "shape" and node.type == "member_expression":
        return schema_params(module, node.child_by_field_name("object"), depth + 1)
    chain = _zod_chain(module, node, depth)
    if chain is None:
        return None
    base, base_call, methods = chain
    if base in _OBJECT_BASES and all(m in _KEEPING for m, _ in methods):
        args = arguments(base_call)
        return schema_params(module, args[0], depth + 1) if args else None
    return None


def classify_schema(module: JsModule, node, depth: int = 0) -> Param:
    """How much one field schema constrains its value."""
    resolved = _resolve(module, node, depth)
    if resolved is None:
        return Param.FREE
    module, node, depth = resolved
    if node.type == "member_expression":  # `Schema.shape.field`
        obj = node.child_by_field_name("object")
        if obj.type == "member_expression" and text(obj.child_by_field_name("property")) == "shape":
            params = schema_params(module, obj, depth + 1)
            if params is not None:
                return params.get(text(node.child_by_field_name("property")), Param.FREE)
    chain = _zod_chain(module, node, depth)
    if chain is None:
        return Param.FREE
    base, base_call, methods = chain
    args = arguments(base_call) if base_call is not None else []
    if base in _ENUM_BASES:
        result = Param.CONSTRAINED
    elif base in _SCALAR_BASES:
        result = Param.SCALAR
    elif base in _STRING_BASES:
        result = Param.FREE
    elif base in ("array", "optional", "nullable") and args:
        result = classify_schema(module, args[0], depth + 1)
    elif base == "union" and args and unwrap(args[0]).type == "array":
        members = [classify_schema(module, m, depth + 1) for m in unwrap(args[0]).named_children]
        result = _combine(members)
    elif base in _OBJECT_BASES and args:
        params = schema_params(module, args[0], depth + 1)
        result = Param.FREE if params is None else _combine(list(params.values()))
    else:
        return Param.FREE
    for method, call in methods:
        if method == "regex" and base in _STRING_BASES:
            if _anchored(module, arguments(call)):
                result = Param.CONSTRAINED
        elif method not in _KEEPING:
            return Param.FREE  # .or(), .transform(), .passthrough(), ... or something unknown
    return result


def constrains_every_input(params: dict[str, Param] | None) -> bool:
    """No parameter is free text and at least one is an actual allowlist: the schema alone makes
    the tool a trust boundary (D13), whatever the handler does."""
    if not params:
        return False
    values = params.values()
    return Param.FREE not in values and Param.CONSTRAINED in values


def constrains_some_input(params: dict[str, Param] | None) -> bool:
    """At least one parameter is an allowlist. With free parameters as well, the tool is a boundary
    only if none of them reaches a dangerous call (D13 relaxed under D18)."""
    return bool(params) and Param.CONSTRAINED in params.values()


def schema_clears(takes_input: bool, params: dict[str, Param] | None, complete: bool) -> bool:
    """D13 (relaxed under D18), D20: does the input schema make the tool a boundary candidate?

    The framework validates arguments and rejects before the tool runs, so a constrained parameter
    is a guard on that parameter. With no free text the schema alone suffices. With free text as
    well, it counts only if the body was scanned in full (`complete`); the boundary rule then
    checks that no free parameter reaches a dangerous call (`injectable`).
    """
    return takes_input and (
        constrains_every_input(params) or (complete and constrains_some_input(params))
    )


def _combine(members: list[Param]) -> Param:
    if not members or Param.FREE in members:
        return Param.FREE
    return Param.CONSTRAINED if Param.CONSTRAINED in members else Param.SCALAR


def _resolve(module: JsModule, node, depth: int):
    """Follow identifiers to the schema expression they name (across files)."""
    while depth < _MAX_DEPTH and node is not None:
        node = unwrap(node)
        if node.type in ("identifier", "shorthand_property_identifier"):
            binding = module.lookup(text(node), node)
        else:
            binding = module.namespace_member(node)  # `schemas.Input`
            if binding is None:
                return module, node, depth
        if binding is None or binding.kind != "value":
            return None
        module, node, depth = binding.module, binding.node, depth + 1
    return None


def _shape(module: JsModule, node, depth: int) -> dict[str, Param] | None:
    entries, spreads = object_entries(node)
    out: dict[str, Param] = {}
    for spread in spreads:
        inherited = schema_params(module, spread, depth + 1)
        if inherited is None:
            return None  # unknown extra parameters
        out.update(inherited)
    for key, value in entries.items():
        out[key] = classify_schema(module, value, depth + 1)
    return out


def _zod_chain(module: JsModule, node, depth: int):
    """Decompose `z.string().regex(r)` into ("string", <z.string()>, [("regex", <call>)]).

    Returns None unless the chain starts at the zod import.
    """
    methods: list[tuple[str, object]] = []
    while node is not None and node.type == "call_expression":
        function = unwrap(node.child_by_field_name("function"))
        if function is None or function.type != "member_expression":
            return None
        name = text(function.child_by_field_name("property"))
        receiver = unwrap(function.child_by_field_name("object"))
        root, parts = member_chain(receiver)
        if root is not None and root.type == "identifier" and _is_zod(module, root):
            if not parts or parts == ["z"]:
                return name, node, list(reversed(methods))
            if parts in (["coerce"], ["z", "coerce"]):
                return f"coerce.{name}", node, list(reversed(methods))
        methods.append((name, node))
        if receiver.type == "identifier":  # `BaseName.optional()` on a const schema
            resolved = _resolve(module, receiver, 0)
            if resolved is None:
                return None
            module_of, value, _ = resolved
            inner = _zod_chain(module_of, value, depth + 1) if depth < _MAX_DEPTH else None
            if inner is None:
                return None
            base, call, earlier = inner
            return base, call, earlier + list(reversed(methods))
        node = receiver
    return None


def _is_zod(module: JsModule, identifier) -> bool:
    binding = module.lookup(text(identifier), identifier)
    if binding is None or binding.kind != "import":
        return False
    target = binding.target
    return target == "zod" or target.startswith(("zod.", "zod/"))


def _anchored(module: JsModule, args: list) -> bool:
    """D14: a literal regex anchored at both ends, so the whole value must match it."""
    if not args:
        return False
    resolved = _resolve(module, args[0], 0)
    if resolved is None:
        return False
    node = resolved[1]
    if node.type != "regex":
        return False
    pattern_node = node.child_by_field_name("pattern")
    flags_node = node.child_by_field_name("flags")
    pattern = text(pattern_node) if pattern_node is not None else string_value(node) or ""
    if flags_node is not None and "m" in text(flags_node):
        return False  # ^ and $ would match at any line break
    if not (pattern.startswith("^") and pattern.endswith("$")):
        return False
    body = pattern[1:-1]
    trailing_backslashes = len(body) - len(body.rstrip("\\"))
    if trailing_backslashes % 2:
        return False  # the final $ is a literal dollar sign
    return body not in _MATCH_ANYTHING and not _has_top_level_alternation(body)


def _has_top_level_alternation(body: str) -> bool:
    """`^a|b$` anchors each alternative at only one end."""
    depth = 0
    in_class = False
    escaped = False
    for char in body:
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif in_class:
            in_class = char != "]"
        elif char == "[":
            in_class = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "|" and depth == 0:
            return True
    return False
