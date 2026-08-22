"""Graph stage: classify nodes and build the directed graph.

classify.py applies the capability + source taxonomy (DESIGN.md §2) to each IR node.
builder.py assembles a networkx.DiGraph whose nodes carry classification metadata and
whose edges represent calls / data flow / delegation (DESIGN.md §4).
"""

from agent_boundary_scan.graph.builder import MCP_CLIENT_ID, build_graph, get_node
from agent_boundary_scan.graph.classify import (
    classify_node,
    is_exploitable_sink,
    is_sink,
    is_source,
)

__all__ = [
    "build_graph",
    "get_node",
    "classify_node",
    "is_sink",
    "is_exploitable_sink",
    "is_source",
    "MCP_CLIENT_ID",
]
