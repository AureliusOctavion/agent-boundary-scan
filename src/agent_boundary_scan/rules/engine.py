"""Vulnerability rule engine (DESIGN.md §5).

Turns the taint analysis and graph structure into scored Finding objects for the four v1 rules:

  1. confused-deputy   - an unmitigated source->sink path with no control at all
  2. lethal-trifecta   - one weakly-connected subgraph holds untrusted input + private data +
                         external egress simultaneously (a co-occurrence check, not a path check)
  3. cyclic-delegation - an agent-to-agent delegation cycle (excludes agent<->tool ReAct loops)
  4. guardrail-only    - an unmitigated source->sink path whose only "control" is a guard-named or
                         sanitizer node that is NOT a real §3 boundary (bypassable)

Rules 1 and 4 are mutually exclusive per (source, sink) pair: if any path is completely open it is
confused-deputy; only if every path is gated by a bypassable fake-guard is it guardrail-only.
"""

from __future__ import annotations

import re
from collections import defaultdict
from itertools import islice

import networkx as nx
from pydantic import BaseModel, Field

from agent_boundary_scan.graph.builder import get_node
from agent_boundary_scan.graph.classify import _tokenize, is_sink
from agent_boundary_scan.ir import (
    Capability,
    Confidence,
    EdgeKind,
    NodeKind,
    Severity,
    SourceCategory,
)
from agent_boundary_scan.rules.boundaries import BoundaryInfo
from agent_boundary_scan.rules.scoring import (
    CWE_BY_RULE,
    confidence_rank,
    guardrail_severity,
    min_confidence,
    severity_rank,
    sink_severity,
)
from agent_boundary_scan.rules.taint import TaintAnalysis

_MAX_CYCLE_FINDINGS = 50

# A node "looks like a guard" if its name/description says so...
_GUARD_RE = re.compile(
    r"\b(?:guard|guardrail|guardrails|filter|moderate|moderation|policy|sanitize|sanitizer|"
    r"screen|inspect|review|check|checker|verify|validate|safety)\b"
)
# ...or it only sanitizes (transforms without rejecting).
_SANITIZER_PREFIXES = ("re.sub", "html.escape", "bleach.")
_SANITIZER_SUFFIXES = (".strip", ".replace", ".sanitize", ".clean")

# Capabilities that count as "private/sensitive data access" for the lethal-trifecta rule
# (DESIGN.md §2a: FILE_READ is relevant mainly as a trifecta co-factor).
_PRIVATE_DATA = (Capability.CREDENTIAL_ACCESS, Capability.FILE_READ)


class Finding(BaseModel):
    rule_id: str
    title: str
    severity: Severity
    confidence: Confidence
    cwe: str
    message: str
    source_id: str | None = None
    sink_id: str | None = None
    path: list[str] = Field(default_factory=list)
    nodes_involved: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    # Primary source location for reporting (the anchoring node's provenance).
    file: str | None = None
    line: int | None = None


def run_rules(
    graph: nx.DiGraph,
    taint: TaintAnalysis,
    boundaries: dict[str, BoundaryInfo],
) -> list[Finding]:
    findings: list[Finding] = []
    findings += _confused_deputy_and_guardrail(graph, taint, boundaries)
    findings += _lethal_trifecta(graph)
    findings += _cyclic_delegation(graph)
    findings.sort(
        key=lambda f: (-severity_rank(f.severity), -confidence_rank(f.confidence), f.rule_id)
    )
    return findings


# --------------------------------------------------------------------------- rules 1 & 4


def _confused_deputy_and_guardrail(
    graph: nx.DiGraph, taint: TaintAnalysis, boundaries: dict[str, BoundaryInfo]
) -> list[Finding]:
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for tp in taint.unmitigated:
        groups[(tp.source_id, tp.sink_id)].append(tp)

    findings: list[Finding] = []
    for (src, sink), paths in groups.items():
        clean_path = None
        guarded_path = None
        guard_node = None
        for tp in sorted(paths, key=lambda p: len(p.path)):
            guard = _fake_guard_in_path(graph, tp.path, boundaries)
            if guard is None:
                clean_path = tp
                break
            if guarded_path is None:
                guarded_path, guard_node = tp, guard

        sink_node = get_node(graph, sink)
        base_severity = sink_severity(sink_node.capabilities)
        file, line = _loc(graph, sink)
        confidence_of = lambda p: min_confidence([get_node(graph, n).confidence for n in p])  # noqa: E731

        if clean_path is not None:
            rep = clean_path.path
            findings.append(
                Finding(
                    rule_id="confused-deputy",
                    title="Unvalidated path from untrusted source to privileged sink",
                    severity=base_severity,
                    confidence=confidence_of(rep),
                    cwe=CWE_BY_RULE["confused-deputy"],
                    message=_path_message(graph, src, sink, rep, boundary=None),
                    source_id=src,
                    sink_id=sink,
                    path=rep,
                    evidence=_path_evidence(graph, rep),
                    file=file,
                    line=line,
                )
            )
        else:
            rep = guarded_path.path
            guard_name = get_node(graph, guard_node).name
            findings.append(
                Finding(
                    rule_id="guardrail-only",
                    title="Only control on an untrusted->privileged path is a bypassable guard",
                    severity=guardrail_severity(base_severity),
                    confidence=confidence_of(rep),
                    cwe=CWE_BY_RULE["guardrail-only"],
                    message=_path_message(graph, src, sink, rep, boundary=guard_name),
                    source_id=src,
                    sink_id=sink,
                    path=rep,
                    nodes_involved=[guard_node],
                    evidence=_path_evidence(graph, rep),
                    file=file,
                    line=line,
                )
            )
    return findings


def _fake_guard_in_path(
    graph: nx.DiGraph, path: list[str], boundaries: dict[str, BoundaryInfo]
) -> str | None:
    """First intermediate node that looks like a control but is not a real §3 boundary."""
    for node_id in path[1:-1]:
        if node_id in boundaries:
            continue
        if _looks_like_guard(get_node(graph, node_id)):
            return node_id
    return None


def _looks_like_guard(node) -> bool:
    if _GUARD_RE.search(_tokenize(f"{node.name} {node.description or ''}")):
        return True
    return _has_sanitizer_call(node) and not node.has_rejection


def _has_sanitizer_call(node) -> bool:
    for call in node.detected_calls:
        name = call.qualified_name
        if name.startswith(_SANITIZER_PREFIXES) or name.endswith(_SANITIZER_SUFFIXES):
            return True
    return False


# --------------------------------------------------------------------------- rule 2


def _lethal_trifecta(graph: nx.DiGraph) -> list[Finding]:
    findings: list[Finding] = []
    for component in nx.weakly_connected_components(graph):
        untrusted, private, egress = [], [], []
        for node_id in component:
            node = get_node(graph, node_id)
            if node.source_category is SourceCategory.UNTRUSTED_EXTERNAL:
                untrusted.append(node_id)
            if any(cap in _PRIVATE_DATA for cap in node.capabilities):
                private.append(node_id)
            if Capability.NETWORK_EGRESS in node.capabilities:
                egress.append(node_id)

        if not (untrusted and private and egress):
            continue

        involved = sorted({untrusted[0], private[0], egress[0]})
        confidence = min_confidence([get_node(graph, n).confidence for n in involved])
        u_name = get_node(graph, untrusted[0]).name
        p_name = get_node(graph, private[0]).name
        e_name = get_node(graph, egress[0]).name
        file, line = _loc(graph, egress[0])
        findings.append(
            Finding(
                rule_id="lethal-trifecta",
                title="Lethal trifecta: untrusted input + private data + external egress",
                severity=Severity.HIGH,
                confidence=confidence,
                cwe=CWE_BY_RULE["lethal-trifecta"],
                message=(
                    f"Subgraph co-locates untrusted input ({u_name}), private-data access "
                    f"({p_name}), and external egress ({e_name}) — data exfiltration is possible "
                    f"without a single unvalidated hop being obvious."
                ),
                nodes_involved=involved,
                evidence=_nodes_evidence(graph, involved),
                file=file,
                line=line,
            )
        )
    return findings


# --------------------------------------------------------------------------- rule 3


def _cyclic_delegation(graph: nx.DiGraph) -> list[Finding]:
    agent_ids = [n for n in graph.nodes if get_node(graph, n).kind is NodeKind.AGENT]
    tool_executors = {n for n in agent_ids if _delegates_to_tool(graph, n)}
    candidates = [n for n in agent_ids if n not in tool_executors]
    subgraph = graph.subgraph(candidates)

    findings: list[Finding] = []
    for cycle in islice(nx.simple_cycles(subgraph), _MAX_CYCLE_FINDINGS):
        if len(cycle) < 2:
            continue
        severity, sinks = _cycle_severity(graph, cycle)
        confidence = min_confidence([get_node(graph, n).confidence for n in cycle])
        names = " -> ".join(get_node(graph, n).name for n in cycle)
        file, line = _loc(graph, cycle[0])
        findings.append(
            Finding(
                rule_id="cyclic-delegation",
                title="Agent-to-agent delegation cycle",
                severity=severity,
                confidence=confidence,
                cwe=CWE_BY_RULE["cyclic-delegation"],
                message=(
                    f"Delegation cycle {names} -> {get_node(graph, cycle[0]).name} can re-enter a "
                    f"privileged path and bypass per-hop capability limits."
                    + (
                        f" Reachable privileged sink(s): "
                        f"{', '.join(get_node(graph, s).name for s in sinks)}."
                        if sinks
                        else " No dangerous sink is immediately reachable from the cycle."
                    )
                ),
                nodes_involved=list(cycle),
                evidence=_nodes_evidence(graph, cycle),
                file=file,
                line=line,
            )
        )
    return findings


def _delegates_to_tool(graph: nx.DiGraph, node_id: str) -> bool:
    for _, target, data in graph.out_edges(node_id, data=True):
        if data.get("kind") is EdgeKind.DELEGATION and (
            get_node(graph, target).kind is NodeKind.TOOL
        ):
            return True
    return False


def _cycle_severity(graph: nx.DiGraph, cycle: list[str]) -> tuple[Severity, list[str]]:
    reachable: set[str] = set(cycle)
    for node_id in cycle:
        reachable |= nx.descendants(graph, node_id)
    sinks = [r for r in reachable if is_sink(get_node(graph, r))]
    if not sinks:
        return Severity.LOW, []
    best = Severity.LOW
    for sink_id in sinks:
        sev = sink_severity(get_node(graph, sink_id).capabilities)
        if severity_rank(sev) > severity_rank(best):
            best = sev
    return best, sorted(sinks)


# --------------------------------------------------------------------------- message helpers


def _path_message(
    graph: nx.DiGraph, src: str, sink: str, path: list[str], boundary: str | None
) -> str:
    src_name = get_node(graph, src).name
    sink_name = get_node(graph, sink).name
    caps = ", ".join(get_node(graph, sink).capabilities)
    chain = " -> ".join(get_node(graph, n).name for n in path)
    if boundary is None:
        return (
            f"Untrusted data from '{src_name}' can reach privileged sink '{sink_name}' ({caps}) "
            f"with no trust boundary in between. Path: {chain}."
        )
    return (
        f"Untrusted data from '{src_name}' can reach privileged sink '{sink_name}' ({caps}); the "
        f"only control on the path is '{boundary}', which is not a structural boundary (a "
        f"prompt-based or sanitizer check is bypassable). Path: {chain}."
    )


def _path_evidence(graph: nx.DiGraph, path: list[str]) -> list[str]:
    out: list[str] = []
    for node_id in path:
        node = get_node(graph, node_id)
        if node.classification_evidence:
            out.append(f"{node.name}: {'; '.join(node.classification_evidence)}")
    return out


def _nodes_evidence(graph: nx.DiGraph, node_ids: list[str]) -> list[str]:
    out: list[str] = []
    for node_id in node_ids:
        node = get_node(graph, node_id)
        if node.classification_evidence:
            out.append(f"{node.name}: {'; '.join(node.classification_evidence)}")
    return out


def _loc(graph: nx.DiGraph, node_id: str) -> tuple[str | None, int | None]:
    prov = get_node(graph, node_id).provenance
    return prov.file, prov.line
