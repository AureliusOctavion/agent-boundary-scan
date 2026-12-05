"""Taint analysis: which privileged sinks can untrusted data reach (DESIGN.md §4).

For every (source, sink) pair the question is reachability, not enumeration: is there a route from
the source to the sink that crosses no trust boundary? That is answered exactly by a breadth-first
search on the graph with every boundary node removed (the source itself is never removed: a
boundary only mitigates what flows *through* it). This has no path-length limit and runs in linear
time per source, so it never truncates. An earlier version enumerated simple paths with a 12-edge
cutoff and silently missed longer chains (DESIGN.md §7).

Per pair the result is one `TaintPath`:
  - unmitigated: a shortest boundary-free route (the example path shown to the user);
  - mitigated: no boundary-free route exists, but the sink is reachable through a boundary; the
    path is a shortest route and `boundary` the first boundary on it (informational, for audit).

Neighbours are expanded in sorted order, so the example path chosen among equally short routes is
the same on every run (deterministic output).
"""

from __future__ import annotations

from collections import deque

import networkx as nx
from pydantic import BaseModel, Field

from agent_boundary_scan.graph.builder import get_node
from agent_boundary_scan.graph.classify import is_exploitable_sink, is_source
from agent_boundary_scan.ir import Capability, SourceCategory
from agent_boundary_scan.rules.boundaries import BoundaryInfo


class TaintPath(BaseModel):
    source_id: str
    source_category: SourceCategory
    sink_id: str
    sink_capabilities: list[Capability]
    path: list[str]
    mitigated: bool
    boundary: BoundaryInfo | None = None


class TaintAnalysis(BaseModel):
    paths: list[TaintPath] = Field(default_factory=list)
    # Kept for the pipeline contract; reachability never truncates, so these stay empty.
    truncated: bool = False
    notes: list[str] = Field(default_factory=list)

    @property
    def unmitigated(self) -> list[TaintPath]:
        return [p for p in self.paths if not p.mitigated]

    @property
    def mitigated(self) -> list[TaintPath]:
        return [p for p in self.paths if p.mitigated]


def enumerate_taint_paths(
    graph: nx.DiGraph, boundaries: dict[str, BoundaryInfo]
) -> TaintAnalysis:
    sources = sorted(n for n in graph.nodes if is_source(get_node(graph, n)))
    sinks = sorted(n for n in graph.nodes if is_exploitable_sink(get_node(graph, n)))
    blocked = set(boundaries)

    analysis = TaintAnalysis()
    for src in sources:
        src_node = get_node(graph, src)
        open_tree = _bfs_tree(graph, src, blocked - {src})
        any_tree = None  # computed lazily: only needed when some sink is mitigated

        for sink in sinks:
            sink_node = get_node(graph, sink)

            if src == sink:
                # A node that is both an untrusted source and a privileged sink is only a genuine
                # confused deputy if it performs a *distinct* dangerous action (code exec / file
                # write / credential access) beyond the operation that makes it a source. A node
                # whose only sink capability is NETWORK_EGRESS/AGENT_DELEGATION (e.g. a fetch tool
                # that "brings data" and "makes a network call" in the same call) is not a confused
                # deputy — that would be graph-reachability noise, not dataflow.
                if not _has_distinct_danger(sink_node):
                    continue
                boundary = boundaries.get(src)
                analysis.paths.append(
                    _taint_path(src_node, sink_node, [src], boundary)
                )
                continue

            if sink in open_tree:
                analysis.paths.append(
                    _taint_path(src_node, sink_node, _walk_back(open_tree, sink), None)
                )
                continue

            if any_tree is None:
                any_tree = _bfs_tree(graph, src, set())
            if sink in any_tree:
                path = _walk_back(any_tree, sink)
                boundary = next((boundaries[n] for n in path[1:] if n in boundaries), None)
                analysis.paths.append(_taint_path(src_node, sink_node, path, boundary))

    return analysis


def shortest_open_path(
    graph: nx.DiGraph, src: str, sink: str, blocked: set[str]
) -> list[str] | None:
    """Shortest route src -> sink avoiding `blocked` nodes (src and sink are never blocked)."""
    tree = _bfs_tree(graph, src, blocked - {src, sink})
    return _walk_back(tree, sink) if sink in tree else None


def _bfs_tree(graph: nx.DiGraph, src: str, blocked: set[str]) -> dict[str, str | None]:
    """Parent pointers of a BFS from src that never enters `blocked` nodes.

    Neighbours are visited in sorted order, so the parent chosen for each node (and therefore the
    shortest path walked back from it) does not depend on hash or insertion order.
    """
    parent: dict[str, str | None] = {src: None}
    queue = deque([src])
    while queue:
        current = queue.popleft()
        for nxt in sorted(graph.successors(current)):
            if nxt in parent or nxt in blocked:
                continue
            parent[nxt] = current
            queue.append(nxt)
    return parent


def _walk_back(parent: dict[str, str | None], node: str) -> list[str]:
    path = [node]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


def _taint_path(src_node, sink_node, path, boundary) -> TaintPath:
    return TaintPath(
        source_id=src_node.id,
        source_category=src_node.source_category,
        sink_id=sink_node.id,
        sink_capabilities=sink_node.capabilities,
        path=path,
        mitigated=boundary is not None,
        boundary=boundary,
    )


# Sink capabilities that represent a dangerous action distinct from bringing in / sending data —
# used to filter out same-operation self-node findings (a source==sink fetch tool).
_DISTINCT_DANGER = (Capability.CODE_EXEC, Capability.FILE_WRITE, Capability.CREDENTIAL_ACCESS)


def _has_distinct_danger(node) -> bool:
    return any(cap in _DISTINCT_DANGER for cap in node.capabilities)
