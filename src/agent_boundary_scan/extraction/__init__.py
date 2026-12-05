"""Extraction stage: parse inputs into a normalized IR of nodes and edges.

Supported inputs: MCP server manifests (mcp.py), FastMCP server source (fastmcp.py), and
LangGraph (langgraph.py), OpenAI Agents SDK (openai_agents.py) and CrewAI (crewai.py) Python
source. Shared AST helpers live in common.py. AutoGen, Google ADK etc. are future work
(DESIGN.md §10).
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from agent_boundary_scan.extraction.common import PyModule, load_module
from agent_boundary_scan.extraction.crewai import _imports_crewai, parse_crewai_source
from agent_boundary_scan.extraction.fastmcp import parse_fastmcp_source
from agent_boundary_scan.extraction.langgraph import parse_langgraph_source
from agent_boundary_scan.extraction.mcp import parse_mcp_manifest
from agent_boundary_scan.extraction.openai_agents import (
    _imports_agents_sdk,
    parse_openai_agents_source,
)
from agent_boundary_scan.ir import ExtractionResult

__all__ = [
    "parse_mcp_manifest",
    "parse_langgraph_source",
    "parse_fastmcp_source",
    "parse_openai_agents_source",
    "parse_crewai_source",
    "parse_python_source",
    "PYTHON_PARSERS",
]


@dataclass(frozen=True)
class PythonParser:
    """One framework parser. `gate` (when set) says whether a module imports that framework.

    Gates matter for frameworks that share a constructor name (`Agent(...)` exists in the OpenAI
    Agents SDK, CrewAI, and more to come): a parser only runs on modules that import its framework,
    so it can never mis-read another framework's `Agent`. Ungated parsers key on framework-specific
    constructs (`StateGraph`, `@mcp.tool`) and return nothing on other files.
    """

    name: str
    parse: Callable[[PyModule], ExtractionResult]
    gate: Callable[[ast.AST], bool] | None = None


PYTHON_PARSERS: tuple[PythonParser, ...] = (
    PythonParser("langgraph", parse_langgraph_source),
    PythonParser("fastmcp", parse_fastmcp_source),
    PythonParser("openai_agents", parse_openai_agents_source, _imports_agents_sdk),
    PythonParser("crewai", parse_crewai_source, _imports_crewai),
)


def parse_python_source(path, project=None) -> ExtractionResult:
    """Parse a `.py` file once and run every applicable framework parser on it, merging results.

    Handles any one framework, or (rarely) a file mixing them. With a `project` (ProjectIndex), the
    file is parsed through it and imports resolve to the scan's other files; import problems met
    while extracting this file (ambiguous or missing project names) are reported as unresolved.
    """
    module = project.module(Path(path)) if project is not None else load_module(path)
    if project is not None:
        project.gaps.clear()
    merged = _merge(
        *(
            entry.parse(module)
            for entry in PYTHON_PARSERS
            if entry.gate is None or entry.gate(module.tree)
        )
    )
    if project is not None:
        merged.unresolved.extend(project.gaps)
        project.gaps.clear()
    return merged


def _merge(*results: ExtractionResult) -> ExtractionResult:
    merged = ExtractionResult()
    seen: set[str] = set()
    for result in results:
        for node in result.nodes:
            if node.id not in seen:
                seen.add(node.id)
                merged.nodes.append(node)
        merged.edges.extend(result.edges)
        # Two parsers can report the same construct (e.g. both scan one tool body); keep one.
        merged.unresolved.extend(u for u in result.unresolved if u not in merged.unresolved)
    return merged
