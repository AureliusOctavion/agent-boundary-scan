"""Unit tests for graph construction.

Covers: classification is applied to graph nodes, edges are preserved, START/END and undeclared
endpoints are materialized (no dangling edges), and the MCP implicit-agent-hub synthesis
(DESIGN.md Phase 3 decision A) that makes a flat MCP tool list path-analyzable.
"""

from agent_boundary_scan.graph.builder import MCP_CLIENT_ID, build_graph, get_node
from agent_boundary_scan.ir import (
    START_ID,
    CallEvidence,
    Capability,
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
)


def _lg_node(name, calls=None, origin="langgraph"):
    return Node(
        id=name,
        kind=NodeKind.AGENT,
        name=name,
        provenance=Provenance(origin=origin),
        detected_calls=calls or [],
    )


def _mcp_tool(name, hints=None, description=None):
    return Node(
        id=name,
        kind=NodeKind.TOOL,
        name=name,
        description=description,
        provenance=Provenance(origin="mcp"),
        mcp_annotations=hints or {},
    )


def test_nodes_are_classified_and_carried_on_graph():
    result = ExtractionResult(
        nodes=[_lg_node("act", calls=[CallEvidence(qualified_name="subprocess.run")])]
    )
    graph = build_graph(result)
    node = get_node(graph, "act")
    assert Capability.CODE_EXEC in node.capabilities


def test_edges_preserved_with_kind():
    result = ExtractionResult(
        nodes=[_lg_node("a"), _lg_node("b")],
        edges=[Edge(source="a", target="b", kind=EdgeKind.CALL)],
    )
    graph = build_graph(result)
    assert graph.has_edge("a", "b")
    assert graph.edges["a", "b"]["kind"] is EdgeKind.CALL


def test_start_sentinel_endpoint_is_materialized():
    result = ExtractionResult(
        nodes=[_lg_node("fetch")],
        edges=[Edge(source=START_ID, target="fetch", kind=EdgeKind.CALL)],
    )
    graph = build_graph(result)
    assert START_ID in graph  # edge does not dangle on a bare id
    assert get_node(graph, START_ID).name == "START"


def test_undeclared_endpoint_becomes_unknown_node():
    result = ExtractionResult(
        nodes=[_lg_node("a")],
        edges=[Edge(source="a", target="ghost", kind=EdgeKind.CALL)],
    )
    graph = build_graph(result)
    assert "ghost" in graph
    assert "unknown" in " ".join(get_node(graph, "ghost").classification_evidence)


def test_mcp_hub_synthesized_and_wired_bidirectionally():
    result = ExtractionResult(
        nodes=[
            _mcp_tool("web_fetch", hints={"openWorldHint": True}),
            _mcp_tool("send_email", description="send an email via smtp"),
        ]
    )
    graph = build_graph(result)

    assert MCP_CLIENT_ID in graph
    # client can call each tool, and each tool's output flows back into the client context
    assert graph.has_edge(MCP_CLIENT_ID, "web_fetch")
    assert graph.has_edge("web_fetch", MCP_CLIENT_ID)
    assert graph.has_edge(MCP_CLIENT_ID, "send_email")

    # This yields a walkable source -> hub -> sink path for the confused-deputy rule.
    import networkx as nx

    assert nx.has_path(graph, "web_fetch", "send_email")


def test_no_mcp_hub_for_langgraph_only_graph():
    result = ExtractionResult(nodes=[_lg_node("a"), _lg_node("b")])
    graph = build_graph(result)
    assert MCP_CLIENT_ID not in graph
