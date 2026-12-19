"""Extraction stage: parse inputs into a normalized IR of nodes and edges.

Supported inputs: MCP server manifests (mcp.py), FastMCP server source (fastmcp.py), and
LangGraph (langgraph.py), OpenAI Agents SDK (openai_agents.py), CrewAI (crewai.py), Pydantic AI
(pydantic_ai.py), AutoGen AgentChat (autogen.py), Google ADK (google_adk.py), Anthropic
tool runners (sdk_runners.py) and hand-rolled loops around raw OpenAI / Anthropic calls
(raw_loops.py) Python source. Shared AST helpers live in common.py; cross-file
import resolution in project.py. AG2 and other frameworks are future work (DESIGN.md §10).

Each agent parser also reports the imported agents its edges name (`agent_refs`) and which agent
nodes each module-level variable may hold (`agents`); `_merge` combines both (D35), and renames a
node one parser declares outside any LangGraph graph under a name another parser records as a ref
(`_rename_ref_collisions`), so a ref's edge endpoint is never a node of the file.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from agent_boundary_scan.extraction.autogen import imports_autogen, parse_autogen_source
from agent_boundary_scan.extraction.common import PyModule, load_module
from agent_boundary_scan.extraction.crewai import _imports_crewai, parse_crewai_source
from agent_boundary_scan.extraction.fastmcp import parse_fastmcp_source
from agent_boundary_scan.extraction.google_adk import imports_google_adk, parse_google_adk_source
from agent_boundary_scan.extraction.langgraph import parse_langgraph_source
from agent_boundary_scan.extraction.mcp import parse_mcp_manifest
from agent_boundary_scan.extraction.openai_agents import (
    _imports_agents_sdk,
    parse_openai_agents_source,
)
from agent_boundary_scan.extraction.pydantic_ai import (
    imports_pydantic_ai,
    parse_pydantic_ai_source,
)
from agent_boundary_scan.extraction.raw_loops import imports_model_sdk, parse_raw_loops_source
from agent_boundary_scan.extraction.sdk_runners import imports_anthropic, parse_sdk_runners_source
from agent_boundary_scan.ir import ExtractionResult

__all__ = [
    "parse_mcp_manifest",
    "parse_langgraph_source",
    "parse_fastmcp_source",
    "parse_openai_agents_source",
    "parse_crewai_source",
    "parse_pydantic_ai_source",
    "parse_autogen_source",
    "parse_google_adk_source",
    "parse_sdk_runners_source",
    "parse_raw_loops_source",
    "parse_python_source",
    "PYTHON_PARSERS",
]


@dataclass(frozen=True)
class PythonParser:
    """One framework parser. `gate` (when set) says whether a module imports that framework.

    Gates matter for frameworks that share a constructor name (`Agent(...)` exists in the OpenAI
    Agents SDK, CrewAI, Pydantic AI and Google ADK): a parser only runs on modules that import its
    framework, so it can never mis-read another framework's `Agent`. Ungated parsers key on
    framework-specific constructs (`StateGraph`, `@mcp.tool`) and return nothing on other files.
    """

    name: str
    parse: Callable[[PyModule], ExtractionResult]
    gate: Callable[[ast.AST], bool] | None = None


PYTHON_PARSERS: tuple[PythonParser, ...] = (
    PythonParser("langgraph", parse_langgraph_source),
    PythonParser("fastmcp", parse_fastmcp_source),
    PythonParser("openai_agents", parse_openai_agents_source, _imports_agents_sdk),
    PythonParser("crewai", parse_crewai_source, _imports_crewai),
    PythonParser("pydantic_ai", parse_pydantic_ai_source, imports_pydantic_ai),
    PythonParser("autogen", parse_autogen_source, imports_autogen),
    PythonParser("google_adk", parse_google_adk_source, imports_google_adk),
    PythonParser("sdk_runners", parse_sdk_runners_source, imports_anthropic),
    # Last: a tool a framework or SDK runner declares keeps that node (first wins in _merge), so
    # only wiring nothing declares carries the D3 cap.
    PythonParser("raw_loops", parse_raw_loops_source, imports_model_sdk),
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
    seen: set[tuple[str | None, str]] = set()  # ids are unique per graph (D33), not per file
    ref_names = {ref.name for result in results for ref in result.agent_refs}
    for result in results:
        _rename_ref_collisions(result, ref_names)
        for node in result.nodes:
            if (node.graph, node.id) not in seen:
                seen.add((node.graph, node.id))
                merged.nodes.append(node)
        merged.edges.extend(result.edges)
        # Two parsers can report the same construct (e.g. both scan one tool body); keep one.
        merged.unresolved.extend(u for u in result.unresolved if u not in merged.unresolved)
        # D35: one ref per imported name (the first parser's, in registry order); a variable's
        # agents are the union of every parser's, order-stable.
        kept = {ref.name: ref for ref in merged.agent_refs}
        for ref in result.agent_refs:
            if ref.name not in kept:
                kept[ref.name] = ref
                merged.agent_refs.append(ref)
            else:  # a name some parser refers to strongly is a strong ref (AgentRef.weak)
                kept[ref.name].weak = kept[ref.name].weak and ref.weak
        for var, node_ids in result.agents.items():
            listed = merged.agents.setdefault(var, [])
            listed.extend(i for i in node_ids if i not in listed)
    return merged


def _rename_ref_collisions(result: ExtractionResult, ref_names: set[str]) -> None:
    """D35: a ref's edge endpoint never shares an id with a node of the same file outside any
    LangGraph graph. A node one parser declares (graph None) under the name another parser records
    as an imported agent is renamed `id@line`, with that parser's edges to it; the pipeline then
    reads every graph-None endpoint named like a ref as the ref.

    Only another parser's refs are handled here: within one parser, an edge to a name that is both
    could not be told apart afterwards, so each parser keeps its own node ids off its refs'
    names when it creates them (`_is_import_name`)."""
    own = {ref.name for ref in result.agent_refs}
    renames = {
        node.id: f"{node.id}@{node.provenance.line}"
        for node in result.nodes
        if node.graph is None and node.id in ref_names and node.id not in own
    }
    if not renames:
        return
    for node in result.nodes:
        if node.graph is None and node.id in renames:
            node.id = renames[node.id]
    for edge in result.edges:
        if edge.graph is None:
            edge.source = renames.get(edge.source, edge.source)
            edge.target = renames.get(edge.target, edge.target)
    for var, node_ids in result.agents.items():
        result.agents[var] = [renames.get(i, i) for i in node_ids]
