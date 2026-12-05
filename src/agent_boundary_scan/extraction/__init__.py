"""Extraction stage: parse inputs into a normalized IR of nodes and edges.

Supported inputs: MCP server manifests (mcp.py), FastMCP server source (fastmcp.py), and
LangGraph (langgraph.py), OpenAI Agents SDK (openai_agents.py) and CrewAI (crewai.py) Python
source. Shared AST helpers live in common.py. AutoGen, Google ADK etc. are future work
(DESIGN.md §10).
"""

from agent_boundary_scan.extraction.crewai import parse_crewai_source
from agent_boundary_scan.extraction.fastmcp import parse_fastmcp_source
from agent_boundary_scan.extraction.langgraph import parse_langgraph_source
from agent_boundary_scan.extraction.mcp import parse_mcp_manifest
from agent_boundary_scan.extraction.openai_agents import parse_openai_agents_source
from agent_boundary_scan.ir import ExtractionResult

__all__ = [
    "parse_mcp_manifest",
    "parse_langgraph_source",
    "parse_fastmcp_source",
    "parse_openai_agents_source",
    "parse_crewai_source",
    "parse_python_source",
]


def parse_python_source(path) -> ExtractionResult:
    """Parse a `.py` file against every supported Python framework, merging the results.

    Each parser returns an empty result on a file that isn't its framework (the OpenAI and CrewAI
    parsers are gated on their respective imports to avoid mis-parsing each other's `Agent(...)`),
    so this correctly handles any one framework, or (rarely) a file mixing them.
    """
    return _merge(
        parse_langgraph_source(path),
        parse_fastmcp_source(path),
        parse_openai_agents_source(path),
        parse_crewai_source(path),
    )


def _merge(*results: ExtractionResult) -> ExtractionResult:
    merged = ExtractionResult()
    seen: set[str] = set()
    for result in results:
        for node in result.nodes:
            if node.id not in seen:
                seen.add(node.id)
                merged.nodes.append(node)
        merged.edges.extend(result.edges)
        merged.unresolved.extend(result.unresolved)
    return merged
