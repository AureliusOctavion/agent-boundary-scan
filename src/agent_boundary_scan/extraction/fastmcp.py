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

NOTE: the AST scan helpers are imported from the langgraph module; if a third consumer appears they
should be lifted into a shared extraction._scan module.
"""

from __future__ import annotations

import ast
from pathlib import Path

from agent_boundary_scan.extraction.langgraph import (
    _const_str,
    _index_funcdefs,
    _last_name,
    _scan_body,
)
from agent_boundary_scan.ir import (
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
    Unresolved,
)


def parse_fastmcp_source(path: str | Path) -> ExtractionResult:
    """Parse a FastMCP server file. Returns an empty result if it is not a FastMCP server."""
    p = Path(path)
    src = p.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, filename=str(p))
    except SyntaxError as exc:
        raise ValueError(f"{p}: could not parse Python source: {exc}") from exc

    server_vars = _find_server_vars(tree)
    if not server_vars:
        return ExtractionResult()

    funcdefs = _index_funcdefs(tree)
    result = ExtractionResult()
    seen: set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        meta = _tool_decorator(node, server_vars)
        if meta is None:
            continue
        name, description = meta

        if name in seen:
            result.unresolved.append(
                Unresolved(kind="duplicate_tool_name", detail=name, file=str(p), line=node.lineno)
            )
            continue
        seen.add(name)

        detected, has_rejection, has_allowlist = _scan_body(node, funcdefs)
        result.nodes.append(
            Node(
                id=name,
                kind=NodeKind.TOOL,
                name=name,
                description=description,
                provenance=Provenance(origin="mcp", file=str(p), line=node.lineno),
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
    funcdef: ast.FunctionDef | ast.AsyncFunctionDef, server_vars: set[str]
) -> tuple[str, str | None] | None:
    """If the function is decorated as a FastMCP tool, return (name, description); else None."""
    for decorator in funcdef.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if not (isinstance(target, ast.Attribute) and target.attr == "tool"):
            continue
        if not (isinstance(target.value, ast.Name) and target.value.id in server_vars):
            continue
        name = _decorator_str_kw(decorator, "name") or funcdef.name
        description = _decorator_str_kw(decorator, "description") or ast.get_docstring(funcdef)
        return name, description
    return None


def _decorator_str_kw(decorator: ast.expr, key: str) -> str | None:
    if not isinstance(decorator, ast.Call):
        return None
    for kw in decorator.keywords:
        if kw.arg == key:
            return _const_str(kw.value)
    return None
