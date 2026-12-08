"""One TypeScript/JavaScript file through every framework parser (the counterpart of the Python
parser registry, `PYTHON_PARSERS`).

The file is read once. A parser runs only when the file mentions one of its byte markers, and the
file is parsed with tree-sitter only when some parser will run. Each parser decides from the file's
imports whether it applies (a call named `tool` means something different in every framework) and
says so, so a syntax error is reported once for any file a parser claimed.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from agent_boundary_scan.extraction.typescript.langgraph import MARKERS as LANGGRAPH_MARKERS
from agent_boundary_scan.extraction.typescript.langgraph import parse_langgraph
from agent_boundary_scan.extraction.typescript.mcp_server import MARKERS as MCP_MARKERS
from agent_boundary_scan.extraction.typescript.mcp_server import parse_mcp_server
from agent_boundary_scan.extraction.typescript.source import JsModule, JsProject, line_of, walk
from agent_boundary_scan.ir import ExtractionResult, Unresolved

Parser = Callable[[JsModule, ExtractionResult], bool]
PARSERS: tuple[tuple[tuple[bytes, ...], Parser], ...] = (
    (MCP_MARKERS, parse_mcp_server),
    (LANGGRAPH_MARKERS, parse_langgraph),
)


def parse_javascript_source(path: str | Path, project: JsProject | None = None) -> ExtractionResult:
    """Parse one TS/JS file. Raises ValueError if it cannot be loaded."""
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise ValueError(f"{p}: cannot read: {exc.strerror or exc}") from exc
    result = ExtractionResult()
    parsers = [parse for markers, parse in PARSERS if any(m in data for m in markers)]
    if not parsers:
        return result
    project = project or JsProject(sorted(f for f in p.parent.rglob("*") if f.is_file()))
    module = project.module(p)

    claimed = False
    for parse in parsers:
        claimed = parse(module, result) or claimed

    if claimed and module.root.has_error:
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
