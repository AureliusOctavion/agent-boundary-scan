"""Helpers shared by the TypeScript agent-framework parsers (langgraph.py, ai_sdk.py,
openai_agents.py, sdk_runners.py).

Each framework spells agents and tools differently; what they share is how a tool's body is
scanned (with D13/D20 schema credit), how a callee is matched to a package export through the
imports, how an agent without a variable is named (D21), how per-agent approvals combine
(D19: a tool shared by several agents is approved only if every one of them approves it), and what
a call to a function of the scanned code returns (D23).
"""

from __future__ import annotations

from collections import defaultdict

from agent_boundary_scan.extraction.typescript.handler import scan_handler
from agent_boundary_scan.extraction.typescript.mcp_server import _MAX_DEPTH, _gap, _handler, _value
from agent_boundary_scan.extraction.typescript.source import (
    FUNCTION_TYPES,
    JsModule,
    arguments,
    canonical_name,
    line_of,
    text,
    unwrap,
)
from agent_boundary_scan.extraction.typescript.zod import schema_clears, schema_params
from agent_boundary_scan.ir import (
    EdgeKind,
    ExtractionResult,
    Language,
    Node,
    NodeKind,
    Provenance,
)

ALL = "*"  # every tool (or every node)
_TRANSPARENT_PARENTS = ("await_expression", "parenthesized_expression", "as_expression",
                        "satisfies_expression", "non_null_expression")


def api(module: JsModule, callee) -> tuple[str, str]:
    """(package, exported name) a callee refers to through the imports, e.g.
    ("@langchain/langgraph", "StateGraph"); ("", "") when it is not imported."""
    if callee is None:
        return "", ""
    package, _, attr = canonical_name(module, callee).rpartition(".")
    return package, attr


def callee(node):
    return node.child_by_field_name("function") or node.child_by_field_name("constructor")


def first(call):
    args = arguments(call)
    return args[0] if args else None


def object_value(module: JsModule, expr) -> tuple[JsModule, object] | None:
    """The object literal an expression is or names (constants followed across files)."""
    if expr is None:
        return None
    owner, value = _value(module, expr)
    return (owner, value) if value is not None and value.type == "object" else None


def returned_values(module: JsModule, expr, depth: int = 0) -> list[tuple[JsModule, object]] | None:
    """D23: the values a call to a function defined in the scanned code may return, as (module,
    expression); None when `expr` is not such a call. An arrow function's expression body, or each
    `return` written directly in the function (not in a nested function); a returned call to
    another such function is followed in turn, up to `_MAX_DEPTH`. Arguments are not substituted:
    the function's parameters stay unknown values."""
    call = unwrap(expr)
    if call is None or call.type != "call_expression":
        return None
    function_expr = call.child_by_field_name("function")
    if function_expr is None or unwrap(function_expr).type not in (
        "identifier", "member_expression"
    ):
        return None
    owner, function = _handler(module, function_expr)
    if function is None:
        return None
    out: list[tuple[JsModule, object]] = []
    for value in _returns(function):
        nested = returned_values(owner, value, depth + 1) if depth < _MAX_DEPTH else None
        out.extend(nested if nested is not None else [(owner, value)])
    return out


def _returns(function) -> list:
    body = function.child_by_field_name("body")
    if body is None:
        return []
    if body.type != "statement_block":
        return [unwrap(body)]
    out, stack = [], [body]
    while stack:
        node = stack.pop()
        if node.type == "return_statement":
            if node.named_children:
                out.append(unwrap(node.named_children[0]))
            continue
        stack.extend(
            c for c in reversed(node.named_children)
            if c.type not in FUNCTION_TYPES and c.type not in ("class_declaration", "class")
        )
    return out


def external(package: str) -> bool:
    """Imported from a package (not defined in the scanned code, not a global)."""
    return bool(package) and package.split(".")[0] not in ("local", "this")


def variable_name(node) -> str | None:
    """The variable an expression is assigned to (`const agent = new X()`), if any."""
    parent = node.parent
    while parent is not None and parent.type in _TRANSPARENT_PARENTS:
        parent = parent.parent
    if parent is not None and parent.type == "variable_declarator":
        target = parent.child_by_field_name("name")
        if target is not None and target.type == "identifier":
            return text(target)
    return None


def scan_tool(
    result: ExtractionResult,
    *,
    name: str,
    origin: str,
    module: JsModule,
    at,
    body_module: JsModule,
    body,
    schema: tuple[JsModule, object] | None,
    schema_credit: bool = True,
) -> tuple[Node, JsModule | None, object | None]:
    """Build the TOOL node for one tool definition (`at`) whose function is `body` (None when the
    tool has no body in the scanned code). Returns (node, the function's module, the function).

    The body is scanned with the tool's input tainted, constrained by its zod schema; a schema with
    an allowlisted parameter makes the tool a boundary candidate as for MCP tools (D13, D20), unless
    `schema_credit` is off (the input can be rewritten after validation).
    """
    calls, rejection, allowlist, complete = [], False, False, False
    file, line = str(module.path), line_of(at)
    fn_owner, function = None, None
    params = schema_params(*schema) if schema else None
    if body is not None:
        fn_owner, function = (
            (body_module, body) if body.type in FUNCTION_TYPES else _handler(body_module, body)
        )
        if function is None:
            result.unresolved.append(_gap("unresolved_handler", at, module.path, name))
        else:
            before = len(result.unresolved)
            calls, rejection, allowlist = scan_handler(
                fn_owner, function, takes_input=True, params=params,
                gaps=result.unresolved, name=name,
            )
            complete = not any(g.kind == "analysis_limit" for g in result.unresolved[before:])
            file, line = str(fn_owner.path), line_of(function)
    if function is not None and schema_credit and schema_clears(True, params, complete):  # D20
        allowlist = rejection = True
    node = Node(
        id=name, kind=NodeKind.TOOL, name=name,
        provenance=Provenance(origin=origin, file=file, line=line),
        language=Language.JAVASCRIPT, detected_calls=calls,
        has_rejection=rejection, has_allowlist_check=allowlist,
    )
    return node, fn_owner, function


def apply_tool_approvals(
    result: ExtractionResult, origin: str, approvals: dict[tuple[str | None, str], set[str]]
) -> None:
    """D19: mark a tool as a human-in-the-loop point when every agent in its graph that uses it
    approves it (`approvals`: (graph, agent id) -> tool names it approves, or ALL). The graph is a
    LangGraph builder's key (D33), None for every other agent."""
    delegating: dict[tuple[str | None, str], set[tuple[str | None, str]]] = defaultdict(set)
    for edge in result.edges:
        if edge.kind is EdgeKind.DELEGATION:
            delegating[(edge.graph, edge.target)].add((edge.graph, edge.source))
    for node in result.nodes:
        if node.kind is not NodeKind.TOOL or node.provenance.origin != origin:
            continue
        agents = delegating.get((node.graph, node.id))
        if agents and all(
            ALL in approvals.get(a, ()) or node.id in approvals.get(a, ()) for a in agents
        ):
            node.is_interrupt_point = True
