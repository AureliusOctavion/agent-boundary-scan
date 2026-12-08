"""TypeScript/JavaScript extraction (optional: needs the `ts` extra, decision D1).

source.py loads files with tree-sitter and resolves names and imports; zod.py reads input schemas;
handler.py scans tool handlers (calls, taint, boundary evidence); dispatch.py runs each
framework parser on a file: mcp_server.py (MCP tools) and langgraph.py (LangGraph.js, LangChain JS).
Importing this package does not import tree-sitter: check `available()` before parsing.
"""

from agent_boundary_scan.extraction.typescript.dispatch import parse_javascript_source
from agent_boundary_scan.extraction.typescript.source import (
    INSTALL_HINT,
    JS_SUFFIXES,
    TS_SUFFIXES,
    JsProject,
    available,
)

__all__ = [
    "INSTALL_HINT",
    "JS_SUFFIXES",
    "TS_SUFFIXES",
    "JsProject",
    "available",
    "parse_javascript_source",
]
