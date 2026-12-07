"""FastMCP server-source parser.

Parses a Python MCP server built with FastMCP (`FastMCP(...)` instance + `@mcp.tool` decorators) and
emits IR TOOL nodes carrying HIGH-confidence evidence from the tool *implementation* bodies — unlike
a bare MCP manifest, where only annotation hints and name/description keywords are available. Tools
get `origin="mcp"`, so the graph builder wires them through the synthesized client hub the same way
a manifest's tools are.

Resolved: `@mcp.tool` / `@mcp.tool()` / `@mcp.tool(name=..., description=...)` on a function whose
decorator receiver is a FastMCP instance. Names default to the function name (or the decorator's
`name=`); descriptions default to the docstring (or the decorator's `description=`). Bodies are
scanned interprocedurally (local helpers included), reusing the LangGraph scanner. Resources and
prompts are out of scope for v1.

The AST scan helpers are shared with the other Python parsers via `extraction.common`.
"""

from __future__ import annotations

import ast
from pathlib import Path

from agent_boundary_scan.extraction.common import (
    PyModule,
    _as_module,
    _const_str,
    _last_name,
    _scan_body,
    module_symbols,
)
from agent_boundary_scan.extraction.server_trace import ServerTracer
from agent_boundary_scan.ir import (
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
    Unresolved,
)


def parse_fastmcp_source(path: str | Path | PyModule) -> ExtractionResult:
    """Parse a FastMCP server file. Returns an empty result if it is not a FastMCP server."""
    module = _as_module(path)  # a path, or a module already parsed by parse_python_source
    p, tree = module.path, module.tree

    server_vars = _find_server_vars(tree)
    funcdefs = None
    tracer = ServerTracer()
    result = ExtractionResult()
    seen: set[tuple[str | None, str]] = set()  # (server, name): one name per server

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        meta = _tool_decorator(node)
        if meta is None:
            continue
        receiver, name, description = meta
        keys = tracer.keys(module, receiver, node)
        local = isinstance(receiver, ast.Name) and receiver.id in server_vars
        if not (keys or local or _typed_as_server(receiver, node, tracer, module)):
            continue  # `@agent.tool` and other `.tool` decorators that are not FastMCP

        server = next(iter(keys)) if len(keys) == 1 else None
        if (server, name) in seen:
            result.unresolved.append(
                Unresolved(kind="duplicate_tool_name", detail=name, file=str(p), line=node.lineno)
            )
            continue
        seen.add((server, name))
        if server is None:
            result.unresolved.append(_untraced(name, keys, p, node.lineno))

        if funcdefs is None:
            funcdefs = module_symbols(module)
        detected, has_rejection, has_allowlist = _scan_body(
            node, funcdefs, gaps=result.unresolved, file=str(p)
        )
        result.nodes.append(
            Node(
                id=name,
                kind=NodeKind.TOOL,
                name=name,
                description=description,
                provenance=Provenance(origin="mcp", file=str(p), line=node.lineno),
                server=server,
                detected_calls=detected,
                has_rejection=has_rejection,
                has_allowlist_check=has_allowlist,
            )
        )

    return result


def _find_server_vars(tree: ast.AST) -> set[str]:
    """Names bound to a FastMCP instance, e.g. the `mcp` in `mcp = FastMCP("name")`."""
    out: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and _last_name(node.value.func) == "FastMCP"
        ):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out.add(target.id)
    return out


def _tool_decorator(
    funcdef: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[ast.expr, str, str | None] | None:
    """(receiver, name, description) of a `@<receiver>.tool` / `@<receiver>.tool(...)` decorator."""
    for decorator in funcdef.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if not (isinstance(target, ast.Attribute) and target.attr == "tool"):
            continue
        if not isinstance(target.value, (ast.Name, ast.Attribute)):
            continue
        name = _decorator_str_kw(decorator, "name") or funcdef.name
        description = _decorator_str_kw(decorator, "description") or ast.get_docstring(funcdef)
        return target.value, name, description
    return None


def _typed_as_server(receiver: ast.expr, funcdef, tracer: ServerTracer, module) -> bool:
    """A parameter annotated `FastMCP` (`def register(mcp: FastMCP)`) whose callers are unseen."""
    if not isinstance(receiver, ast.Name):
        return False
    for scope in tracer.enclosing(module, funcdef):
        if isinstance(scope, ast.Lambda):
            continue
        args = scope.args
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            if arg.arg == receiver.id:
                return arg.annotation is not None and _last_name(arg.annotation) == "FastMCP"
    return False


def _untraced(name: str, keys: frozenset[str], path: Path, line: int) -> Unresolved:
    detail = (
        f"{name}: registered on {len(keys)} different servers"
        if keys
        else f"{name}: the server object it is registered on could not be traced"
    )
    return Unresolved(kind="server_not_traced", detail=detail, file=str(path), line=line)


def _decorator_str_kw(decorator: ast.expr, key: str) -> str | None:
    if not isinstance(decorator, ast.Call):
        return None
    for kw in decorator.keywords:
        if kw.arg == key:
            return _const_str(kw.value)
    return None
