"""Extraction stage: parse inputs into a normalized IR of nodes and edges.

Supported inputs (v1): MCP server manifests (mcp.py) and LangGraph Python source
(langgraph.py). Other frameworks are out of scope for v1 (see DESIGN.md §10).
"""

from agent_boundary_scan.extraction.langgraph import parse_langgraph_source
from agent_boundary_scan.extraction.mcp import parse_mcp_manifest

__all__ = ["parse_mcp_manifest", "parse_langgraph_source"]
