"""networkx graph construction.

Classifies every extracted node (via graph.classify) and assembles a networkx.DiGraph that the
later stages (trust-boundary detection, taint reachability, rules) all walk. Each graph node
carries its classified IR Node under the "node" attribute; each edge carries its EdgeKind.

Two synthesis steps make otherwise-unwalkable inputs analyzable:

  - **START/END and unknown endpoints** are materialized as nodes so edges never dangle. START/END
    are inert control sentinels; an edge endpoint that was never declared as a node (possible after
    a dynamic construct) becomes an explicit unknown placeholder rather than a silent bare node.

  - **MCP implicit agent hub** (DESIGN.md §3, Phase 3 decision A): an MCP manifest is a flat,
    edgeless tool list. Real MCP usage exposes all of a server's tools to one LLM session that can
    call them in any order, so an untrusted-source tool's output can reach a privileged sink tool
    through the shared agent context. We model that by synthesizing one client node wired to every
    tool (client -> tool = calls, tool -> client = output flows back). Conservative by design: it
    assumes all tools are co-reachable, which can over-connect if they are not (documented).
"""

from __future__ import annotations

import networkx as nx

from agent_boundary_scan.graph.classify import classify_node
from agent_boundary_scan.ir import (
    END_ID,
    START_ID,
    Capability,
    Confidence,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
    SourceCategory,
)

MCP_CLIENT_ID = "__mcp_client__"
_CONTROL_IDS = {START_ID, END_ID}


def build_graph(result: ExtractionResult) -> nx.DiGraph:
    """Classify nodes and build the analysis graph. Mutates result.nodes in place (classifies)."""
    graph = nx.DiGraph()

    for node in result.nodes:
        classify_node(node)
        graph.add_node(node.id, node=node)

    _add_mcp_hub(result, graph)

    for edge in result.edges:
        _ensure_endpoint(graph, edge.source)
        _ensure_endpoint(graph, edge.target)
        # D41: two IR edges on one pair stay one graph edge; it is a handoff if either one is.
        handoff = edge.handoff or (
            graph.has_edge(edge.source, edge.target)
            and graph.edges[edge.source, edge.target].get("handoff", False)
        )
        graph.add_edge(edge.source, edge.target, kind=edge.kind, handoff=handoff)

    # A tool returns its result to the agent that called it: add a data-flow back-edge for each
    # delegation, so an untrusted tool's output can flow back into the agent and on to a sink tool
    # (mirrors the MCP hub's bidirectional wiring). Without this, agent->tool-only graphs would only
    # ever fire the co-occurrence trifecta rule, never a source->sink path through an agent's tools.
    for source, target, data in list(graph.edges(data=True)):
        if data.get("kind") is EdgeKind.DELEGATION and not graph.has_edge(target, source):
            graph.add_edge(target, source, kind=EdgeKind.DATA_FLOW)

    return graph


def get_node(graph: nx.DiGraph, node_id: str) -> Node:
    """Fetch the classified IR Node stored on a graph node."""
    return graph.nodes[node_id]["node"]


def _add_mcp_hub(result: ExtractionResult, graph: nx.DiGraph) -> None:
    tool_ids = [n.id for n in result.nodes if n.provenance.origin == "mcp"]
    if not tool_ids:
        return

    hub = Node(
        id=MCP_CLIENT_ID,
        kind=NodeKind.AGENT,
        name="mcp_client",
        provenance=Provenance(origin="synthetic"),
        capabilities=[Capability.READ_ONLY_QUERY],
        source_category=SourceCategory.USER_INPUT,
        confidence=Confidence.HIGH,
        source_confidence=Confidence.HIGH,
        capability_confidence={Capability.READ_ONLY_QUERY: Confidence.HIGH},
        classification_evidence=["synthetic: MCP client hub (all tools co-reachable)"],
    )
    graph.add_node(hub.id, node=hub)

    for tool_id in tool_ids:
        graph.add_edge(hub.id, tool_id, kind=EdgeKind.CALL)       # client calls the tool
        graph.add_edge(tool_id, hub.id, kind=EdgeKind.DATA_FLOW)  # tool output re-enters context


def _ensure_endpoint(graph: nx.DiGraph, node_id: str) -> None:
    """Materialize an edge endpoint that has no node yet, so edges never dangle on bare ids."""
    if node_id in graph:
        return
    if node_id in _CONTROL_IDS:
        name = "START" if node_id == START_ID else "END"
        node = _synthetic_node(
            node_id, name, Confidence.HIGH, f"synthetic: {name} control sentinel"
        )
    else:
        # An edge endpoint that was never declared as a node (e.g. after a dynamic construct).
        node = _synthetic_node(
            node_id, node_id, Confidence.LOW, "synthetic: undeclared edge endpoint (unknown node)"
        )
    graph.add_node(node_id, node=node)


def _synthetic_node(node_id: str, name: str, confidence: Confidence, evidence: str) -> Node:
    return Node(
        id=node_id,
        kind=NodeKind.AGENT,
        name=name,
        provenance=Provenance(origin="synthetic"),
        capabilities=[Capability.READ_ONLY_QUERY],
        source_category=SourceCategory.TRUSTED_INTERNAL,
        confidence=confidence,
        classification_evidence=[evidence],
    )
