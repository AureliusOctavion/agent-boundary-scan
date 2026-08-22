"""Taint path enumeration (DESIGN.md §4).

Walks the classified graph for paths from a taint source (UNTRUSTED_EXTERNAL / USER_INPUT) to a
privileged sink, recording for each whether it crosses a trust boundary. Both mitigated and
unmitigated paths are returned: unmitigated paths are what the rule engine turns into findings,
while mitigated paths are informational so a reviewer can audit the analyzer's boundary calls.

Path enumeration is bounded (length cutoff, per-pair cap, global cap). Any truncation is recorded
in `notes` and flagged via `truncated` — never silent, since a silently dropped path reads as "no
vulnerability here" (DESIGN.md §7).
"""

from __future__ import annotations

import networkx as nx
from pydantic import BaseModel, Field

from agent_boundary_scan.graph.builder import get_node
from agent_boundary_scan.graph.classify import is_exploitable_sink, is_source
from agent_boundary_scan.ir import Capability, SourceCategory
from agent_boundary_scan.rules.boundaries import BoundaryInfo

DEFAULT_CUTOFF = 12
DEFAULT_MAX_PATHS_PER_PAIR = 64
DEFAULT_MAX_TOTAL_PATHS = 2000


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
    truncated: bool = False
    notes: list[str] = Field(default_factory=list)

    @property
    def unmitigated(self) -> list[TaintPath]:
        return [p for p in self.paths if not p.mitigated]

    @property
    def mitigated(self) -> list[TaintPath]:
        return [p for p in self.paths if p.mitigated]


def enumerate_taint_paths(
    graph: nx.DiGraph,
    boundaries: dict[str, BoundaryInfo],
    *,
    cutoff: int = DEFAULT_CUTOFF,
    max_paths_per_pair: int = DEFAULT_MAX_PATHS_PER_PAIR,
    max_total_paths: int = DEFAULT_MAX_TOTAL_PATHS,
) -> TaintAnalysis:
    sources = [n for n in graph.nodes if is_source(get_node(graph, n))]
    sinks = [n for n in graph.nodes if is_exploitable_sink(get_node(graph, n))]

    analysis = TaintAnalysis()
    total = 0

    for src in sources:
        src_node = get_node(graph, src)
        for sink in sinks:
            if total >= max_total_paths:
                analysis.truncated = True
                analysis.notes.append(
                    f"stopped after {max_total_paths} total paths; some pairs not enumerated"
                )
                return analysis

            sink_node = get_node(graph, sink)

            if src == sink:
                # A node that is both an untrusted source and a privileged sink is only a genuine
                # confused deputy if it performs a *distinct* dangerous action (code exec / file
                # write / credential access) beyond the operation that makes it a source. A node
                # whose only sink capability is NETWORK_EGRESS/AGENT_DELEGATION (e.g. a fetch tool
                # that is "brings data" and "makes a network call" in the same call) is not a
                # confused deputy — that would be graph-reachability noise, not dataflow.
                if not _has_distinct_danger(sink_node):
                    continue
                boundary = boundaries.get(src)
                analysis.paths.append(
                    TaintPath(
                        source_id=src,
                        source_category=src_node.source_category,
                        sink_id=sink,
                        sink_capabilities=sink_node.capabilities,
                        path=[src],
                        mitigated=boundary is not None,
                        boundary=boundary,
                    )
                )
                total += 1
                continue

            for count, path in enumerate(nx.all_simple_paths(graph, src, sink, cutoff=cutoff)):
                if count >= max_paths_per_pair:
                    analysis.truncated = True
                    analysis.notes.append(
                        f"paths {src} -> {sink} capped at {max_paths_per_pair}"
                    )
                    break
                if total >= max_total_paths:
                    analysis.truncated = True
                    analysis.notes.append(
                        f"stopped after {max_total_paths} total paths; some pairs not enumerated"
                    )
                    return analysis
                boundary = _first_boundary(path, boundaries)
                analysis.paths.append(
                    TaintPath(
                        source_id=src,
                        source_category=src_node.source_category,
                        sink_id=sink,
                        sink_capabilities=sink_node.capabilities,
                        path=path,
                        mitigated=boundary is not None,
                        boundary=boundary,
                    )
                )
                total += 1

    return analysis


# Sink capabilities that represent a dangerous action distinct from bringing in / sending data —
# used to filter out same-operation self-node findings (a source==sink fetch tool).
_DISTINCT_DANGER = (Capability.CODE_EXEC, Capability.FILE_WRITE, Capability.CREDENTIAL_ACCESS)


def _has_distinct_danger(node) -> bool:
    return any(cap in _DISTINCT_DANGER for cap in node.capabilities)


def _first_boundary(
    path: list[str], boundaries: dict[str, BoundaryInfo]
) -> BoundaryInfo | None:
    """A boundary anywhere after the source (including the sink) mitigates the path."""
    for node_id in path[1:]:
        if node_id in boundaries:
            return boundaries[node_id]
    return None
