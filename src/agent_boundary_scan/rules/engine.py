"""Vulnerability rule engine (DESIGN.md §5).

Turns the taint analysis and graph structure into scored Finding objects for the five rules:

  1. confused-deputy   - an unmitigated source->sink path with no control at all
  2. lethal-trifecta   - one weakly-connected subgraph holds untrusted input + private data +
                         external egress simultaneously (a co-occurrence check, not a path check)
  3. cyclic-delegation - an agent-to-agent delegation cycle (drops LangGraph ReAct loops, D38)
  4. guardrail-only    - an unmitigated source->sink path whose only "control" is a guard-named or
                         sanitizer node that is NOT a real §3 boundary (bypassable)

  5. tool-injection    - a TOOL's own input parameter flows unsanitized to a dangerous sink in its
                         body (intra-tool value taint; additive, never suppresses rules 1-4)

Rules 1 and 4 are mutually exclusive per (source, sink) pair: if any path is completely open it is
confused-deputy; only if every path is gated by a bypassable fake-guard is it guardrail-only.

Inferred wiring (D3): a finding that exists only through nodes whose wiring was inferred (a
hand-rolled loop, D30; `Node.wiring_inferred`) has its confidence capped at MEDIUM, with a note in
its evidence. It is capped only when no route (rules 1, 4), connected trio (rule 2), cycle (rule 3)
or tool (rule 5) avoids such nodes; severity is never changed.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque

import networkx as nx
from pydantic import BaseModel, Field

from agent_boundary_scan.graph.builder import get_node
from agent_boundary_scan.graph.classify import (
    _tokenize,
    capability_confidence,
    exploitable_capabilities,
    is_sink,
    source_confidence,
)
from agent_boundary_scan.ir import (
    Capability,
    Confidence,
    EdgeKind,
    NodeKind,
    Severity,
    SourceCategory,
    danger_rank,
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
from agent_boundary_scan.rules.taint import TaintAnalysis, shortest_open_path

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


class CapabilityScore(BaseModel):
    """Severity and confidence for one capability of a finding's sink (D7)."""

    capability: Capability
    severity: Severity
    confidence: Confidence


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
    # Per-capability (severity, confidence), worst severity first. The finding's own severity and
    # confidence are the first entry's. The CI gate trips if ANY entry meets both thresholds, so a
    # certain HIGH capability is not hidden behind a guessed CRITICAL one. Empty for rules that are
    # not about one sink's capabilities.
    capability_scores: list[CapabilityScore] = Field(default_factory=list)
    # Set only on suppressed findings: the `trusted_boundaries` entries that cleared it (D8).
    suppressed_by: list[str] = Field(default_factory=list)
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
    findings.sort(key=finding_sort_key)
    return findings


# --------------------------------------------------------------------------- D3: inferred wiring

_INFERRED_NOTE = (
    "confidence capped at MEDIUM (D3): this finding rests on tool wiring inferred from a "
    "hand-rolled loop, not declared by a framework"
)


def _inferred(graph: nx.DiGraph) -> set[str]:
    return {n for n in graph.nodes if get_node(graph, n).wiring_inferred}


def _cap(finding: Finding) -> Finding:
    """Lower the finding's confidence (and each capability's) to at most MEDIUM, with a note."""
    def capped(conf: Confidence) -> Confidence:
        return min_confidence([conf, Confidence.MEDIUM])

    finding.confidence = capped(finding.confidence)
    for score in finding.capability_scores:
        score.confidence = capped(score.confidence)
    finding.evidence.append(_INFERRED_NOTE)
    return finding


def _only_inferred_routes(
    graph: nx.DiGraph, sources: list[str], sink: str, blocked: set[str], inferred: set[str]
) -> bool:
    """True if no source reaches the sink on a route avoiding `blocked` and inferred nodes."""
    if not inferred:
        return False
    if sink in inferred:
        return True
    for src in sources:
        if src in inferred:
            continue
        if shortest_open_path(graph, src, sink, blocked | inferred) is not None:
            return False
    return True


def finding_sort_key(f: Finding) -> tuple:
    """Total order: worst first, then a stable tie-break that never depends on graph build order."""
    return (
        -severity_rank(f.severity),
        -confidence_rank(f.confidence),
        f.rule_id,
        f.file or "",
        f.line or 0,
        f.sink_id or "",
        f.path,
        f.nodes_involved,
    )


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

    # Nodes that look like a control but are not a real boundary (rule 4's "fake guards").
    fake_guards = {
        n for n in graph.nodes if n not in boundaries and _looks_like_guard(get_node(graph, n))
    }

    inferred = _inferred(graph)
    findings: list[Finding] = []
    for sink, paths in sorted(by_sink.items()):
        # Rule 1 needs a route with neither a boundary nor a fake guard. The taint example path is
        # only the shortest open route, so if it passes a fake guard, search again avoiding them
        # (a longer unguarded route still makes this confused-deputy, not guardrail-only).
        clean: list[list[str]] = []
        for tp in paths:
            if _fake_guard_in_path(graph, tp.path, boundaries) is None:
                clean.append(tp.path)
                continue
            route = shortest_open_path(graph, tp.source_id, sink, set(boundaries) | fake_guards)
            if route is not None:
                clean.append(route)
        sources = sorted({tp.source_id for tp in paths})
        sink_node = get_node(graph, sink)
        src_conf = _best_source_confidence(graph, sources)
        file, line = _loc(graph, sink)

        if clean:
            rep = min(clean, key=lambda p: (len(p), p))
            scores = _capability_scores(sink_node, src_conf, lambda sev: sev)
            findings.append(
                Finding(
                    rule_id="confused-deputy",
                    title="Unvalidated path from untrusted source to privileged sink",
                    severity=scores[0].severity,
                    confidence=scores[0].confidence,
                    capability_scores=scores,
                    cwe=CWE_BY_RULE["confused-deputy"],
                    message=_sink_message(graph, sources, sink, rep, guard=None),
                    remediation=remediation.confused_deputy(
                        [scores[0].capability], sink_node.name, sink_node.language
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
            if _only_inferred_routes(
                graph, sources, sink, set(boundaries) | fake_guards, inferred
            ):
                _cap(findings[-1])
        else:
            rep = min((tp.path for tp in paths), key=lambda p: (len(p), p))
            guard_node = _fake_guard_in_path(graph, rep, boundaries)
            guard_name = get_node(graph, guard_node).name
            scores = _capability_scores(sink_node, src_conf, guardrail_severity)
            findings.append(
                Finding(
                    rule_id="guardrail-only",
                    title="Only control on an untrusted->privileged path is a bypassable guard",
                    severity=scores[0].severity,
                    confidence=scores[0].confidence,
                    capability_scores=scores,
                    cwe=CWE_BY_RULE["guardrail-only"],
                    message=_sink_message(graph, sources, sink, rep, guard=guard_name),
                    remediation=remediation.guardrail_only(
                        [scores[0].capability], sink_node.name, guard_name, sink_node.language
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
            if _only_inferred_routes(graph, sources, sink, set(boundaries), inferred):
                _cap(findings[-1])
    return findings


def _best_source_confidence(graph: nx.DiGraph, sources: list[str]) -> Confidence:
    """How sure we are that untrusted data enters: the best source signal among the sources that
    reach the sink (one solid source confirms the exposure)."""
    best = Confidence.LOW
    for src in sources:
        conf = source_confidence(get_node(graph, src))
        if confidence_rank(conf) > confidence_rank(best):
            best = conf
    return best


def _capability_scores(sink_node, src_conf: Confidence, adjust) -> list[CapabilityScore]:
    """(severity, confidence) per exploitable capability of the sink, worst severity first.

    Confidence for a capability is the weaker of the source signal and that capability's own
    evidence; intermediate routing nodes are left out, since their default classification says
    nothing about this flow. `adjust` maps the no-boundary severity (guardrail-only lowers it).
    """
    scores = [
        CapabilityScore(
            capability=cap,
            severity=adjust(sink_severity([cap])),
            confidence=min_confidence([src_conf, capability_confidence(sink_node, cap)]),
        )
        for cap in exploitable_capabilities(sink_node)
    ]
    if not scores:  # defensive: taint only reports exploitable sinks, so this should not happen
        raise AssertionError(f"sink {sink_node.id} has no exploitable capability")
    scores.sort(
        key=lambda s: (
            -severity_rank(s.severity), -confidence_rank(s.confidence), danger_rank(s.capability)
        )
    )
    return scores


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
    inferred = _inferred(graph)
    for component in components:
        # Each leg: (confidence of that role's own evidence, node id). The best-evidenced node is
        # chosen per leg, and the finding's confidence is the weakest of the three legs (D7).
        untrusted, private, egress = [], [], []
        for node_id in component:
            node = get_node(graph, node_id)
            if node.source_category is SourceCategory.UNTRUSTED_EXTERNAL:
                untrusted.append((source_confidence(node), node_id))
            held = [c for c in _PRIVATE_DATA if c in node.capabilities]
            if held:
                best = max((capability_confidence(node, c) for c in held), key=confidence_rank)
                private.append((best, node_id))
            if Capability.NETWORK_EGRESS in node.capabilities:
                egress.append((capability_confidence(node, Capability.NETWORK_EGRESS), node_id))

        if not (untrusted and private and egress):
            continue
        capped = not _trifecta_without(graph, component, inferred)

        legs = [min(leg, key=lambda x: (-confidence_rank(x[0]), x[1])) for leg in
                (untrusted, private, egress)]
        (_, u_id), (_, p_id), (_, e_id) = legs
        involved = sorted({u_id, p_id, e_id})
        confidence = min_confidence([conf for conf, _ in legs])
        u_name = get_node(graph, u_id).name
        p_name = get_node(graph, p_id).name
        e_name = get_node(graph, e_id).name
        file, line = _loc(graph, e_id)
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
        if capped:
            _cap(findings[-1])
    return findings


def _trifecta_without(graph: nx.DiGraph, component: list[str], inferred: set[str]) -> bool:
    """Do the three legs still meet in one connected part once inferred nodes are removed?"""
    if not inferred.intersection(component):
        return True
    rest = graph.subgraph(n for n in component if n not in inferred)
    for part in nx.weakly_connected_components(rest):
        nodes = [get_node(graph, n) for n in part]
        if (any(n.source_category is SourceCategory.UNTRUSTED_EXTERNAL for n in nodes)
                and any(c in n.capabilities for n in nodes for c in _PRIVATE_DATA)
                and any(Capability.NETWORK_EGRESS in n.capabilities for n in nodes)):
            return True
    return False


# --------------------------------------------------------------------------- rule 3


def _cyclic_delegation(
    graph: nx.DiGraph, boundaries: dict[str, BoundaryInfo]
) -> list[Finding]:
    agent_ids = [n for n in graph.nodes if get_node(graph, n).kind is NodeKind.AGENT]
    # Exclude trust-boundary nodes (e.g. human-approval interrupts): a cycle through one is an
    # approval loop, not delegation abuse. Agents that have tools take part (D38); ReAct tool loops
    # are dropped per group below.
    candidates = {n for n in agent_ids if n not in boundaries}
    # Only delegation counts (DESIGN.md rule 3): CALL / DELEGATION edges. A DATA_FLOW edge is a
    # result returning to its caller or shared context (a team conversation, the MCP hub), and
    # following it would turn every parent/sub-agent pair into a "cycle".
    subgraph = nx.subgraph_view(
        graph,
        filter_node=lambda n: n in candidates,
        filter_edge=lambda u, v: graph.edges[u, v].get("kind") is not EdgeKind.DATA_FLOW,
    )

    # Agents that can delegate around in loops form a strongly connected component (SCC). Report
    # one finding per SCC with one example cycle, rather than every elementary cycle: the number of
    # cycles is exponential in dense graphs (a fully connected 12-agent graph did not finish), and
    # the old 50-cycle cap silently dropped the rest. SCCs are linear time and need no cap.
    groups = sorted(
        sorted(c) for c in nx.strongly_connected_components(subgraph) if len(c) >= 2
    )

    findings: list[Finding] = []
    for members in groups:
        if _is_react_tool_loop(graph, members):
            continue
        cycle = _example_cycle(subgraph, members[0])
        severity, sinks = _cycle_severity(graph, members)
        if not sinks:
            # A cycle that cannot reach any dangerous sink has no privilege to bypass to — the
            # rule's premise is re-entering a privileged path, so this is not an actionable finding.
            continue
        confidence = min_confidence([get_node(graph, n).confidence for n in cycle])
        names = " -> ".join(get_node(graph, n).name for n in cycle)
        group = (
            f" It is one of {len(members)} agents that can all delegate to each other "
            f"({', '.join(get_node(graph, n).name for n in members)})."
            if len(members) > len(cycle)
            else ""
        )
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
                    f"sink(s): {', '.join(get_node(graph, s).name for s in sinks)}.{group}"
                ),
                nodes_involved=members,
                evidence=_nodes_evidence(graph, cycle),
                file=file,
                line=line,
            )
        )
        if any(get_node(graph, n).wiring_inferred for n in members):
            _cap(findings[-1])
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
                remediation=remediation.tool_injection(node.injectable, node.language),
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
        if node.wiring_inferred:
            _cap(findings[-1])
    return findings


def _example_cycle(subgraph: nx.DiGraph, start: str) -> list[str]:
    """A shortest cycle through `start` (which lies in a non-trivial SCC, so one exists).

    BFS from start's successors back to start, expanding neighbours in sorted order so the example
    is deterministic. Returned without repeating `start` at the end.
    """
    parent: dict[str, str | None] = {}
    queue: deque[str] = deque()
    for nxt in sorted(subgraph.successors(start)):
        if nxt != start and nxt not in parent:
            parent[nxt] = None
            queue.append(nxt)
    while queue:
        current = queue.popleft()
        if subgraph.has_edge(current, start):
            path = [current]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return [start, *reversed(path)]
        for nxt in sorted(subgraph.successors(current)):
            if nxt != start and nxt not in parent:
                parent[nxt] = current
                queue.append(nxt)
    raise AssertionError(f"{start} is in a strongly connected component but has no cycle")


def _is_react_tool_loop(graph: nx.DiGraph, members: list[str]) -> bool:
    """D38: is this group a LangGraph ReAct loop (`agent <-> tools`) rather than delegation?

    The shape is two LangGraph nodes, one of which runs the tools (a `ToolNode` or a hand-written
    executor). Either the other node has no tools of its own, or it has bound some of the same
    tools (`bind_tools`). Two nodes with different tools (a researcher and a coder handing off to
    each other) are peers, and their loop is reported. Agent SDKs keep an agent's tools on the agent
    itself, so there a loop between agents with tools is a handoff loop and is reported. A
    LangGraph supervisor with no tools and a single tool-using worker has the ReAct shape and is
    missed; with two or more workers the group is larger and is reported.

    D41: a pair joined by a handoff edge (langgraph-swarm `create_handoff_tool`), in either
    direction, is two agents handing off, never a tool loop, so it is not dropped.
    """
    if len(members) != 2:
        return False
    if not all(get_node(graph, n).provenance.origin == "langgraph" for n in members):
        return False
    a, b = members
    if any(graph.has_edge(u, v) and graph.edges[u, v].get("handoff", False)
           for u, v in ((a, b), (b, a))):
        return False
    first, second = (_tools_of(graph, n) for n in members)
    if not first and not second:
        return False
    return not first or not second or bool(first & second)


def _tools_of(graph: nx.DiGraph, node_id: str) -> set[str]:
    """The TOOL nodes this node delegates to."""
    return {
        target for _, target, data in graph.out_edges(node_id, data=True)
        if data.get("kind") is EdgeKind.DELEGATION and get_node(graph, target).kind is NodeKind.TOOL
    }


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
