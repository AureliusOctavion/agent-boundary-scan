"""Vulnerability rule engine (DESIGN.md §5).

Turns the taint analysis and graph structure into scored Finding objects for the five rules:

  1. confused-deputy   - an unmitigated source->sink path with no control at all
  2. lethal-trifecta   - one weakly-connected subgraph holds untrusted input + private data +
                         external egress simultaneously (a co-occurrence check, not a path check)
  3. cyclic-delegation - an agent-to-agent delegation cycle (excludes agent<->tool ReAct loops)
  4. guardrail-only    - an unmitigated source->sink path whose only "control" is a guard-named or
                         sanitizer node that is NOT a real §3 boundary (bypassable)

  5. tool-injection    - a TOOL's own input parameter flows unsanitized to a dangerous sink in its
                         body (intra-tool value taint; additive, never suppresses rules 1-4)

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
from agent_boundary_scan.rules import remediation
from agent_boundary_scan.rules.boundaries import BoundaryInfo
from agent_boundary_scan.rules.scoring import (
    CWE_BY_INJECTION_SINK,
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
    sources: list[str] = Field(default_factory=list)  # all untrusted sources reaching this sink
    path: list[str] = Field(default_factory=list)
    nodes_involved: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    # What to change to clear the finding (static advice; see rules/remediation.py).
    remediation: str = ""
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
    findings += _cyclic_delegation(graph, boundaries)
    findings += _tool_injection(graph, boundaries)
    findings.sort(
        key=lambda f: (-severity_rank(f.severity), -confidence_rank(f.confidence), f.rule_id)
    )
    return findings


# --------------------------------------------------------------------------- rules 1 & 4


def _confused_deputy_and_guardrail(
    graph: nx.DiGraph, taint: TaintAnalysis, boundaries: dict[str, BoundaryInfo]
) -> list[Finding]:
    # Aggregate by sink: report each dangerous sink reachable from untrusted data ONCE, listing all
    # the sources that reach it, rather than one finding per source x sink pair. This collapses the
    # redundant paths a shared-context graph (e.g. the MCP hub) produces without losing any signal.
    by_sink: dict[str, list] = defaultdict(list)
    for tp in taint.unmitigated:
        by_sink[tp.sink_id].append(tp)

    findings: list[Finding] = []
    for sink, paths in by_sink.items():
        clean = [tp for tp in paths if _fake_guard_in_path(graph, tp.path, boundaries) is None]
        sources = sorted({tp.source_id for tp in paths})
        sink_node = get_node(graph, sink)
        base_severity = sink_severity(sink_node.capabilities)
        confidence = _best_path_confidence(graph, paths)
        file, line = _loc(graph, sink)

        if clean:
            rep = min(clean, key=lambda p: len(p.path)).path
            findings.append(
                Finding(
                    rule_id="confused-deputy",
                    title="Unvalidated path from untrusted source to privileged sink",
                    severity=base_severity,
                    confidence=confidence,
                    cwe=CWE_BY_RULE["confused-deputy"],
                    message=_sink_message(graph, sources, sink, rep, guard=None),
                    remediation=remediation.confused_deputy(
                        sink_node.capabilities, sink_node.name
                    ),
                    source_id=rep[0],
                    sink_id=sink,
                    sources=sources,
                    path=rep,
                    evidence=_nodes_evidence(graph, rep),
                    file=file,
                    line=line,
                )
            )
        else:
            rep = min(paths, key=lambda p: len(p.path)).path
            guard_node = _fake_guard_in_path(graph, rep, boundaries)
            guard_name = get_node(graph, guard_node).name
            findings.append(
                Finding(
                    rule_id="guardrail-only",
                    title="Only control on an untrusted->privileged path is a bypassable guard",
                    severity=guardrail_severity(base_severity),
                    confidence=confidence,
                    cwe=CWE_BY_RULE["guardrail-only"],
                    message=_sink_message(graph, sources, sink, rep, guard=guard_name),
                    remediation=remediation.guardrail_only(
                        sink_node.capabilities, sink_node.name, guard_name
                    ),
                    source_id=rep[0],
                    sink_id=sink,
                    sources=sources,
                    path=rep,
                    nodes_involved=[guard_node],
                    evidence=_nodes_evidence(graph, rep),
                    file=file,
                    line=line,
                )
            )
    return findings


def _best_path_confidence(graph: nx.DiGraph, paths: list) -> Confidence:
    """Highest (most certain) confidence among the paths reaching a sink.

    A path's confidence is the weaker of its SOURCE and SINK classifications — the two nodes whose
    classification actually drives the finding. Intermediate routing nodes (agents that just hand
    off) are left out: their default READ_ONLY classification should not dilute confidence in a
    HIGH-evidence source->sink. Across paths we take the best, since one solid path confirms reach.
    """
    best: Confidence | None = None
    for tp in paths:
        source_conf = get_node(graph, tp.source_id).confidence
        sink_conf = get_node(graph, tp.sink_id).confidence
        conf = min_confidence([source_conf, sink_conf])
        if best is None or confidence_rank(conf) > confidence_rank(best):
            best = conf
    return best if best is not None else Confidence.LOW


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
    # Sort components and their nodes so the chosen representative nodes (and thus the message and
    # nodes_involved) are deterministic — set iteration order varies across processes.
    components = sorted(sorted(c) for c in nx.weakly_connected_components(graph))
    for component in components:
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
                remediation=remediation.lethal_trifecta(),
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


def _cyclic_delegation(
    graph: nx.DiGraph, boundaries: dict[str, BoundaryInfo]
) -> list[Finding]:
    agent_ids = [n for n in graph.nodes if get_node(graph, n).kind is NodeKind.AGENT]
    # Exclude tool-executors (ReAct tool loops) and trust-boundary nodes (e.g. human-approval
    # interrupts): a cycle through those is a tool/approval loop, not delegation abuse.
    excluded = {n for n in agent_ids if _delegates_to_tool(graph, n) or n in boundaries}
    candidates = [n for n in agent_ids if n not in excluded]
    subgraph = graph.subgraph(candidates)

    # Canonicalize each cycle (rotate to start at its min node) and sort them, so both the finding
    # order and each cycle's node order are deterministic — simple_cycles' order is not guaranteed.
    raw_cycles = [c for c in nx.simple_cycles(subgraph) if len(c) >= 2]
    cycles = sorted(_canonical_cycle(c) for c in raw_cycles)

    findings: list[Finding] = []
    for cycle in islice(cycles, _MAX_CYCLE_FINDINGS):
        severity, sinks = _cycle_severity(graph, cycle)
        if not sinks:
            # A cycle that cannot reach any dangerous sink has no privilege to bypass to — the
            # rule's premise is re-entering a privileged path, so this is not an actionable finding.
            continue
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
                remediation=remediation.cyclic_delegation(),
                message=(
                    f"Delegation cycle {names} -> {get_node(graph, cycle[0]).name} can re-enter a "
                    f"privileged path and bypass per-hop capability limits. Reachable privileged "
                    f"sink(s): {', '.join(get_node(graph, s).name for s in sinks)}."
                ),
                nodes_involved=list(cycle),
                evidence=_nodes_evidence(graph, cycle),
                file=file,
                line=line,
            )
        )
    return findings


# --------------------------------------------------------------------------- rule 5: tool-injection


def _tool_injection(graph: nx.DiGraph, boundaries: dict[str, BoundaryInfo]) -> list[Finding]:
    """A tool whose own input flows (unsanitized) to a dangerous sink — directly injectable.

    This is intra-tool value-level taint (the VIPER-MCP axis), complementary to the graph-reach
    rules: it flags a classic injection bug in the tool's implementation (command injection, SSRF,
    unsafe file write) independent of whether untrusted data reaches it across the graph. A tool
    that validates its input (a trust boundary) is not treated as injectable.
    """
    findings: list[Finding] = []
    for node_id in sorted(graph.nodes):
        if node_id in boundaries:
            continue
        node = get_node(graph, node_id)
        if not node.injectable:
            continue
        worst = node.injectable[0]  # sorted most-dangerous first
        file, line = _loc(graph, node_id)
        caps = ", ".join(node.injectable)
        findings.append(
            Finding(
                rule_id="tool-injection",
                title="Tool input flows unsanitized to a dangerous sink (directly injectable)",
                severity=sink_severity(node.injectable),
                confidence=Confidence.HIGH,  # value-level flow observed in the tool body
                cwe=CWE_BY_INJECTION_SINK.get(worst, CWE_BY_RULE["tool-injection"]),
                remediation=remediation.tool_injection(node.injectable),
                message=(
                    f"Tool '{node.name}' passes its own input to a dangerous sink ({caps}) without "
                    f"validation — an attacker-controllable argument (prompt injection) can inject "
                    f"into it directly, independent of the surrounding graph."
                ),
                sink_id=node_id,
                nodes_involved=[node_id],
                evidence=_nodes_evidence(graph, [node_id]),
                file=file,
                line=line,
            )
        )
    return findings


def _canonical_cycle(cycle: list[str]) -> list[str]:
    """Rotate a cycle to start at its smallest node, for a stable, deterministic representation."""
    start = cycle.index(min(cycle))
    return cycle[start:] + cycle[:start]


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


def _sink_message(
    graph: nx.DiGraph, sources: list[str], sink: str, path: list[str], guard: str | None
) -> str:
    sink_name = get_node(graph, sink).name
    caps = ", ".join(get_node(graph, sink).capabilities)
    src_names = ", ".join(get_node(graph, s).name for s in sources)
    chain = " -> ".join(get_node(graph, n).name for n in path)
    if guard is None:
        return (
            f"Untrusted data (from: {src_names}) can reach privileged sink '{sink_name}' ({caps}) "
            f"with no trust boundary in between. Example path: {chain}."
        )
    return (
        f"Untrusted data (from: {src_names}) can reach privileged sink '{sink_name}' ({caps}); the "
        f"only control on the path is '{guard}', not a structural boundary (a prompt-based or "
        f"sanitizer check is bypassable). Example path: {chain}."
    )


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
