"""Cyclic delegation must scale and never silently drop cycles (review, same defect class as bug 1).

The rule used to enumerate every elementary cycle and keep the first 50, without flagging it: a
fully connected 12-agent graph did not finish in 100s, and 10 agents produced exactly 50 findings
with `truncated: false`. Agents that can delegate around in loops form a strongly connected
component (SCC); the rule now reports one finding per SCC, with one example cycle, in linear time.
"""

import time

from agent_boundary_scan.config import Config
from agent_boundary_scan.graph.builder import build_graph
from agent_boundary_scan.ir import (
    CallEvidence,
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
)
from agent_boundary_scan.rules.boundaries import detect_boundaries
from agent_boundary_scan.rules.engine import run_rules
from agent_boundary_scan.rules.taint import enumerate_taint_paths


def _agent(node_id, calls=(), has_rejection=False):
    return Node(
        id=node_id,
        kind=NodeKind.AGENT,
        name=node_id,
        provenance=Provenance(origin="langgraph"),
        detected_calls=[CallEvidence(qualified_name=c) for c in calls],
        has_rejection=has_rejection,
    )


def _cycles(result):
    graph = build_graph(result)
    boundaries = detect_boundaries(graph, Config())
    findings = run_rules(graph, enumerate_taint_paths(graph, boundaries), boundaries)
    return [f for f in findings if f.rule_id == "cyclic-delegation"]


def _call(a, b):
    return Edge(source=a, target=b, kind=EdgeKind.CALL)


def test_fully_connected_agents_finish_fast_with_one_finding():
    n = 25
    nodes = [_agent(f"a{i:02d}", ["subprocess.run"]) for i in range(n)]
    edges = [_call(x.id, y.id) for x in nodes for y in nodes if x is not y]
    start = time.monotonic()
    found = _cycles(ExtractionResult(nodes=nodes, edges=edges))
    assert time.monotonic() - start < 5
    assert len(found) == 1
    assert len(found[0].nodes_involved) == n  # every member of the loop group is named


def test_separate_loops_are_separate_findings():
    nodes = [_agent(i, ["subprocess.run"]) for i in ("a", "b", "c", "d")]
    edges = [_call("a", "b"), _call("b", "a"), _call("c", "d"), _call("d", "c")]
    found = _cycles(ExtractionResult(nodes=nodes, edges=edges))
    assert sorted(tuple(f.nodes_involved) for f in found) == [("a", "b"), ("c", "d")]


def test_example_cycle_is_a_real_shortest_cycle_through_the_first_member():
    # a -> b -> c -> a and a -> c -> a share one loop group; the example must be a real cycle.
    nodes = [_agent(i, ["subprocess.run"]) for i in ("a", "b", "c")]
    edges = [_call("a", "b"), _call("b", "c"), _call("c", "a"), _call("a", "c")]
    (finding,) = _cycles(ExtractionResult(nodes=nodes, edges=edges))
    assert "Delegation cycle a -> c -> a" in finding.message


def test_loop_with_no_reachable_sink_is_not_reported():
    nodes = [_agent("a"), _agent("b")]
    assert _cycles(ExtractionResult(nodes=nodes, edges=[_call("a", "b"), _call("b", "a")])) == []


def test_boundary_breaks_the_loop():
    nodes = [_agent("a", ["subprocess.run"]), _agent("gate", ["re.fullmatch"], has_rejection=True)]
    edges = [_call("a", "gate"), _call("gate", "a")]
    assert _cycles(ExtractionResult(nodes=nodes, edges=edges)) == []


def test_self_loop_alone_is_not_delegation_abuse():
    nodes = [_agent("a", ["subprocess.run"])]
    assert _cycles(ExtractionResult(nodes=nodes, edges=[_call("a", "a")])) == []


def test_helper_budget_exhaustion_is_reported_not_silent(tmp_path):
    """Body scanning follows at most 100 local helpers; hitting that limit must be visible."""
    from agent_boundary_scan.pipeline import scan_path

    helpers = "\n".join(f"def h{i}(x):\n    return h{i + 1}(x)" for i in range(150))
    src = (
        "import subprocess\nfrom langgraph.prebuilt import create_react_agent\n"
        f"{helpers}\ndef h150(x):\n    return subprocess.run(x, shell=True)\n"
        "def deep_tool(cmd):\n    return h0(cmd)\n"
        "agent = create_react_agent(model, [deep_tool])\n"
    )
    p = tmp_path / "graph.py"
    p.write_text(src, encoding="utf-8")
    kinds = [u.kind for u in scan_path(p).unresolved]
    assert "analysis_limit" in kinds


def test_helper_chain_within_budget_is_fully_followed(tmp_path):
    from agent_boundary_scan.pipeline import scan_path

    helpers = "\n".join(f"def h{i}(x):\n    return h{i + 1}(x)" for i in range(20))
    src = (
        "import subprocess, requests\nfrom langgraph.prebuilt import create_react_agent\n"
        f"{helpers}\ndef h20(x):\n    return subprocess.run(x, shell=True)\n"
        "def fetch(u):\n    return requests.get(u).text\n"
        "def deep_tool(cmd):\n    return h0(cmd)\n"
        "agent = create_react_agent(model, [fetch, deep_tool])\n"
    )
    p = tmp_path / "graph.py"
    p.write_text(src, encoding="utf-8")
    result = scan_path(p)
    assert result.unresolved == []
    assert any(f.sink_id == "deep_tool" for f in result.findings)
