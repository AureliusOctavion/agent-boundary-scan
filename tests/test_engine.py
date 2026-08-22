"""Unit tests for the rule engine (DESIGN.md §5).

Built end-to-end (ExtractionResult -> graph -> boundaries -> taint -> rules) so each rule is
exercised against the real pipeline, including the tricky negatives (ReAct loop is not a cycle;
a validated path produces no finding).
"""

from agent_boundary_scan.config import Config
from agent_boundary_scan.graph.builder import build_graph
from agent_boundary_scan.ir import (
    CallEvidence,
    Confidence,
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
    Severity,
)
from agent_boundary_scan.rules.boundaries import detect_boundaries
from agent_boundary_scan.rules.engine import run_rules
from agent_boundary_scan.rules.taint import enumerate_taint_paths


def _node(node_id, calls=None, name=None, has_rejection=False, kind=NodeKind.AGENT):
    return Node(
        id=node_id,
        kind=kind,
        name=name or node_id,
        provenance=Provenance(origin="langgraph"),
        detected_calls=[CallEvidence(qualified_name=c) for c in (calls or [])],
        has_rejection=has_rejection,
    )


def _findings(result, config=None):
    graph = build_graph(result)
    boundaries = detect_boundaries(graph, config or Config())
    taint = enumerate_taint_paths(graph, boundaries)
    return run_rules(graph, taint, boundaries)


def _by_rule(findings, rule_id):
    return [f for f in findings if f.rule_id == rule_id]


def test_confused_deputy_finding():
    result = ExtractionResult(
        nodes=[
            _node("web_search", name="web_search"),
            _node("run_shell", calls=["subprocess.run"], name="run_shell"),
        ],
        edges=[Edge(source="web_search", target="run_shell", kind=EdgeKind.CALL)],
    )
    findings = _by_rule(_findings(result), "confused-deputy")
    assert len(findings) == 1
    f = findings[0]
    assert f.severity is Severity.CRITICAL  # CODE_EXEC sink
    assert f.confidence is Confidence.LOW  # weakest link: web_search classified by keyword
    assert f.cwe == "CWE-441"
    assert f.path == ["web_search", "run_shell"]


def test_guardrail_only_finding_when_only_control_is_a_fake_guard():
    result = ExtractionResult(
        nodes=[
            _node("web_search", name="web_search"),
            _node("moderation", name="moderation"),  # guard-named, but not a real boundary
            _node("run_shell", calls=["subprocess.run"], name="run_shell"),
        ],
        edges=[
            Edge(source="web_search", target="moderation", kind=EdgeKind.CALL),
            Edge(source="moderation", target="run_shell", kind=EdgeKind.CALL),
        ],
    )
    findings = _findings(result)
    assert _by_rule(findings, "confused-deputy") == []
    guardrail = _by_rule(findings, "guardrail-only")
    assert len(guardrail) == 1
    assert guardrail[0].severity is Severity.HIGH  # CRITICAL down one tier
    assert "moderation" in guardrail[0].nodes_involved


def test_direct_open_path_beats_guarded_path_as_confused_deputy():
    # Same sink reachable both directly and via a fake guard -> the open path wins (Rule 1).
    result = ExtractionResult(
        nodes=[
            _node("web_search", name="web_search"),
            _node("moderation", name="moderation"),
            _node("run_shell", calls=["subprocess.run"], name="run_shell"),
        ],
        edges=[
            Edge(source="web_search", target="run_shell", kind=EdgeKind.CALL),
            Edge(source="web_search", target="moderation", kind=EdgeKind.CALL),
            Edge(source="moderation", target="run_shell", kind=EdgeKind.CALL),
        ],
    )
    findings = _findings(result)
    assert len(_by_rule(findings, "confused-deputy")) == 1
    assert _by_rule(findings, "guardrail-only") == []


def test_validated_path_produces_no_finding():
    result = ExtractionResult(
        nodes=[
            _node("web_search", name="web_search"),
            _node("gate", calls=["re.fullmatch"], has_rejection=True, name="gate"),
            _node("run_shell", calls=["subprocess.run"], name="run_shell"),
        ],
        edges=[
            Edge(source="web_search", target="gate", kind=EdgeKind.CALL),
            Edge(source="gate", target="run_shell", kind=EdgeKind.CALL),
        ],
    )
    findings = _findings(result)
    assert _by_rule(findings, "confused-deputy") == []
    assert _by_rule(findings, "guardrail-only") == []


def test_self_node_network_egress_only_is_not_flagged():
    # A fetch tool (untrusted source + NETWORK_EGRESS, same operation) is not a confused deputy.
    result = ExtractionResult(nodes=[_node("web_fetch", calls=["requests.get"], name="web_fetch")])
    assert _by_rule(_findings(result), "confused-deputy") == []


def test_self_node_with_distinct_danger_is_flagged():
    # ...but a node that fetches untrusted content AND execs it in one body IS a confused deputy.
    result = ExtractionResult(
        nodes=[_node("fx", calls=["requests.get", "subprocess.run"], name="fx")]
    )
    findings = _by_rule(_findings(result), "confused-deputy")
    assert len(findings) == 1
    assert findings[0].sink_id == "fx"


def test_findings_aggregated_by_sink_with_sources_listed():
    # Two untrusted sources reaching one sink -> a single finding listing both sources.
    result = ExtractionResult(
        nodes=[
            _node("web_a", name="web_search"),
            _node("web_b", name="web_scrape"),
            _node("run_shell", calls=["subprocess.run"], name="run_shell"),
        ],
        edges=[
            Edge(source="web_a", target="run_shell", kind=EdgeKind.CALL),
            Edge(source="web_b", target="run_shell", kind=EdgeKind.CALL),
        ],
    )
    findings = _by_rule(_findings(result), "confused-deputy")
    assert len(findings) == 1
    assert set(findings[0].sources) == {"web_a", "web_b"}


def _mcp_tool(node_id, calls):
    return Node(
        id=node_id,
        kind=NodeKind.TOOL,
        name=node_id,
        provenance=Provenance(origin="mcp"),
        detected_calls=calls,
    )


def test_hardcoded_exec_tool_is_not_a_confused_deputy_sink():
    # A tool with a hardcoded command (subprocess with a constant arg) is reachable from the MCP hub
    # but not exploitable — it must not be over-flagged as confused-deputy.
    result = ExtractionResult(
        nodes=[_mcp_tool("uptime", [CallEvidence(qualified_name="subprocess.run", tainted=False)])]
    )
    assert _by_rule(_findings(result), "confused-deputy") == []


def test_injectable_exec_tool_is_still_flagged():
    result = ExtractionResult(
        nodes=[_mcp_tool("run", [CallEvidence(qualified_name="subprocess.run", tainted=True)])]
    )
    assert _by_rule(_findings(result), "confused-deputy")


def test_file_write_with_constant_open_is_never_suppressed():
    # A fixed open(path, "w") is not injectable through open's args, yet the tool may still write
    # untrusted content. CODE_EXEC-only suppression must NOT clear FILE_WRITE (no false negative).
    write_tool = _mcp_tool(
        "save", [CallEvidence(qualified_name="open", detail="mode=w", tainted=False)]
    )
    assert _by_rule(_findings(ExtractionResult(nodes=[write_tool])), "confused-deputy")


def test_lethal_trifecta_finding():
    result = ExtractionResult(
        nodes=[
            _node("asst", name="assistant"),
            _node("t_web", name="web_search", kind=NodeKind.TOOL),
            _node("t_key", calls=["os.getenv"], name="get_key", kind=NodeKind.TOOL),
            _node("t_post", calls=["requests.post"], name="post_data", kind=NodeKind.TOOL),
        ],
        edges=[
            Edge(source="asst", target="t_web", kind=EdgeKind.DELEGATION),
            Edge(source="asst", target="t_key", kind=EdgeKind.DELEGATION),
            Edge(source="asst", target="t_post", kind=EdgeKind.DELEGATION),
        ],
    )
    findings = _by_rule(_findings(result), "lethal-trifecta")
    assert len(findings) == 1
    assert findings[0].severity is Severity.HIGH
    assert set(findings[0].nodes_involved) == {"t_web", "t_key", "t_post"}


def test_agent_to_agent_cycle_is_flagged():
    # A supervisor<->worker cycle that can reach a dangerous action from the cycle.
    result = ExtractionResult(
        nodes=[
            _node("supervisor", name="supervisor"),
            _node("worker", name="worker"),
            _node("danger", calls=["subprocess.run"], name="danger"),
        ],
        edges=[
            Edge(source="supervisor", target="worker", kind=EdgeKind.CALL),
            Edge(source="worker", target="supervisor", kind=EdgeKind.CALL),
            Edge(source="worker", target="danger", kind=EdgeKind.CALL),
        ],
    )
    findings = _by_rule(_findings(result), "cyclic-delegation")
    assert len(findings) == 1
    assert set(findings[0].nodes_involved) == {"supervisor", "worker"}


def test_cycle_with_no_reachable_dangerous_sink_is_not_flagged():
    # A pure routing cycle that can't reach any privileged action has nothing to bypass to.
    result = ExtractionResult(
        nodes=[_node("a", name="agent_a"), _node("b", name="agent_b")],
        edges=[
            Edge(source="a", target="b", kind=EdgeKind.CALL),
            Edge(source="b", target="a", kind=EdgeKind.CALL),
        ],
    )
    assert _by_rule(_findings(result), "cyclic-delegation") == []


def test_react_agent_tool_loop_is_not_a_cycle_finding():
    # assistant <-> tools(executor delegating to a TOOL) must NOT be reported as delegation cycle.
    result = ExtractionResult(
        nodes=[
            _node("assistant", name="assistant"),
            _node("tools", name="tools"),
            _node("real_tool", name="real_tool", kind=NodeKind.TOOL),
        ],
        edges=[
            Edge(source="assistant", target="tools", kind=EdgeKind.CALL),
            Edge(source="tools", target="assistant", kind=EdgeKind.CALL),
            Edge(source="tools", target="real_tool", kind=EdgeKind.DELEGATION),
        ],
    )
    assert _by_rule(_findings(result), "cyclic-delegation") == []


def test_findings_sorted_by_severity_descending():
    # A CRITICAL confused-deputy and a HIGH lethal-trifecta should come out worst-first.
    result = ExtractionResult(
        nodes=[
            _node("asst", name="assistant"),
            _node("t_web", name="web_search", kind=NodeKind.TOOL),
            _node("t_key", calls=["os.getenv"], name="get_key", kind=NodeKind.TOOL),
            _node("t_post", calls=["requests.post"], name="post", kind=NodeKind.TOOL),
            _node("run_shell", calls=["subprocess.run"], name="run_shell"),
            _node("web2", name="web_scrape"),
        ],
        edges=[
            Edge(source="asst", target="t_web", kind=EdgeKind.DELEGATION),
            Edge(source="asst", target="t_key", kind=EdgeKind.DELEGATION),
            Edge(source="asst", target="t_post", kind=EdgeKind.DELEGATION),
            Edge(source="web2", target="run_shell", kind=EdgeKind.CALL),
        ],
    )
    findings = _findings(result)
    severities = [f.severity for f in findings]
    assert severities[0] is Severity.CRITICAL
    assert Severity.HIGH in severities
    from agent_boundary_scan.rules.scoring import severity_rank

    ranks = [severity_rank(s) for s in severities]
    assert ranks == sorted(ranks, reverse=True)
