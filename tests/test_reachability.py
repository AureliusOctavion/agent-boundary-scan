"""Taint analysis must find a source->sink path regardless of its length (review bug 1).

Path enumeration used to stop at 12 edges without saying so: a web fetch feeding a shell through 12
or more intermediate nodes produced no finding, even with --strict. Analysis is now reachability on
the graph with trust-boundary nodes removed, which has no length limit. These tests are written
against the requirement (any length, any graph shape, boundaries still respected), not the old
enumeration.
"""

import networkx as nx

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
from agent_boundary_scan.pipeline import scan_path
from agent_boundary_scan.rules.boundaries import detect_boundaries
from agent_boundary_scan.rules.taint import enumerate_taint_paths


def _node(node_id, calls=(), has_rejection=False):
    return Node(
        id=node_id,
        kind=NodeKind.AGENT,
        name=node_id,
        provenance=Provenance(origin="langgraph"),
        detected_calls=[CallEvidence(qualified_name=c) for c in calls],
        has_rejection=has_rejection,
    )


def _chain(n_middle, gate_at=None):
    """fetch -> step0 -> ... -> step{n-1} -> act, optionally with a real validator at one step."""
    nodes = [_node("fetch", ["requests.get"])]
    for i in range(n_middle):
        if i == gate_at:
            nodes.append(_node(f"step{i}", ["re.fullmatch"], has_rejection=True))
        else:
            nodes.append(_node(f"step{i}"))
    nodes.append(_node("act", ["subprocess.run"]))
    ids = [n.id for n in nodes]
    pairs = zip(ids, ids[1:], strict=False)
    edges = [Edge(source=a, target=b, kind=EdgeKind.CALL) for a, b in pairs]
    return ExtractionResult(nodes=nodes, edges=edges)


def _analyze(result, config=None):
    graph = build_graph(result)
    return enumerate_taint_paths(graph, detect_boundaries(graph, config or Config()))


def test_long_chains_are_found_at_every_length():
    for n in (0, 1, 11, 12, 13, 40, 200):
        analysis = _analyze(_chain(n))
        hits = [p for p in analysis.unmitigated if (p.source_id, p.sink_id) == ("fetch", "act")]
        assert hits, f"missed a {n}-step chain"
        assert len(hits[0].path) == n + 2
        assert not analysis.truncated


def test_a_validator_anywhere_on_a_long_chain_still_mitigates():
    analysis = _analyze(_chain(40, gate_at=33))
    assert not [p for p in analysis.unmitigated if p.sink_id == "act"]
    mitigated = [p for p in analysis.mitigated if p.sink_id == "act"]
    assert mitigated and mitigated[0].boundary.node_id == "step33"


def test_bypass_around_a_validator_is_found():
    # fetch -> gate -> act is mitigated, but a second route fetch -> side -> act is not.
    result = _chain(1, gate_at=0)
    result.nodes.append(_node("side"))
    result.edges += [
        Edge(source="fetch", target="side", kind=EdgeKind.CALL),
        Edge(source="side", target="act", kind=EdgeKind.CALL),
    ]
    hit = [p for p in _analyze(result).unmitigated if p.sink_id == "act"]
    assert hit and hit[0].path == ["fetch", "side", "act"]


def test_example_path_is_a_shortest_unmitigated_path_and_deterministic():
    # Two equally short open routes; the example must be one of them, and the same every run.
    result = _chain(1)  # fetch -> step0 -> act
    result.nodes.append(_node("alt"))
    result.edges += [
        Edge(source="fetch", target="alt", kind=EdgeKind.CALL),
        Edge(source="alt", target="act", kind=EdgeKind.CALL),
    ]
    paths = {tuple(_analyze(result).unmitigated[0].path) for _ in range(5)}
    assert len(paths) == 1
    assert paths.pop() in {("fetch", "step0", "act"), ("fetch", "alt", "act")}


def test_dense_graph_is_fast_and_complete():
    # A fully connected 30-agent graph has astronomically many simple paths; reachability must
    # still answer every pair without truncating.
    result = _chain(30)
    ids = [n.id for n in result.nodes]
    result.edges = [
        Edge(source=a, target=b, kind=EdgeKind.CALL) for a in ids for b in ids if a != b
    ]
    analysis = _analyze(result)
    assert any(p.sink_id == "act" for p in analysis.unmitigated)
    assert not analysis.truncated


def test_end_to_end_long_langgraph_chain_is_flagged(tmp_path):
    n = 14
    lines = [
        "import requests, subprocess",
        "from langgraph.graph import StateGraph, START, END",
        "def fetch(state):\n    return {'d': requests.get(state['u']).text}",
    ]
    lines += [f"def step{i}(state):\n    return state" for i in range(n)]
    lines += ["def act(state):\n    subprocess.run(state['d'], shell=True)\n    return state"]
    lines += ["g = StateGraph(dict)", "g.add_node('fetch', fetch)"]
    lines += [f"g.add_node('step{i}', step{i})" for i in range(n)]
    lines += ["g.add_node('act', act)", "g.add_edge(START, 'fetch')"]
    lines += ["g.add_edge('fetch', 'step0')"]
    lines += [f"g.add_edge('step{i}', 'step{i + 1}')" for i in range(n - 1)]
    lines += [f"g.add_edge('step{n - 1}', 'act')", "g.add_edge('act', END)"]
    p = tmp_path / "graph.py"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = scan_path(p)
    assert [f.rule_id for f in result.findings] == ["confused-deputy"]


def test_reachability_agrees_with_brute_force_on_random_graphs():
    """Independent oracle: on small random graphs, compare against exhaustive path enumeration."""
    import random

    rng = random.Random(7)
    for trial in range(200):
        n = rng.randint(3, 8)
        nodes = [_node("src", ["requests.get"])]
        for i in range(n):
            kind = rng.random()
            if kind < 0.2:
                nodes.append(_node(f"v{i}", ["re.fullmatch"], has_rejection=True))  # boundary
            elif kind < 0.35:
                nodes.append(_node(f"v{i}", ["subprocess.run"]))  # sink
            else:
                nodes.append(_node(f"v{i}"))
        ids = [x.id for x in nodes]
        edges = [
            Edge(source=a, target=b, kind=EdgeKind.CALL)
            for a in ids for b in ids if a != b and rng.random() < 0.3
        ]
        result = ExtractionResult(nodes=nodes, edges=edges)
        graph = build_graph(result)
        boundaries = detect_boundaries(graph, Config())
        got = {p.sink_id for p in enumerate_taint_paths(graph, boundaries).unmitigated
               if p.source_id == "src"}
        sinks = [x for x in ids if x != "src" and "subprocess.run" in
                 [c.qualified_name for c in graph.nodes[x]["node"].detected_calls]]
        expected = set()
        for sink in sinks:
            for path in nx.all_simple_paths(graph, "src", sink):
                if not any(node in boundaries for node in path[1:]):
                    expected.add(sink)
                    break
        assert got == expected, (trial, got, expected)


def test_longer_unguarded_route_beats_a_shorter_fake_guarded_one(tmp_path):
    """Rule 1 vs rule 4: if ANY open route skips the fake guard, it is confused-deputy (full
    severity), even when the shortest open route goes through the fake guard."""
    from agent_boundary_scan.rules.engine import run_rules

    result = ExtractionResult(
        nodes=[
            _node("fetch", ["requests.get"]),
            _node("moderation_check"),  # looks like a guard, is not a boundary
            _node("hop1"),
            _node("hop2"),
            _node("act", ["subprocess.run"]),
        ],
        edges=[
            Edge(source="fetch", target="moderation_check", kind=EdgeKind.CALL),
            Edge(source="moderation_check", target="act", kind=EdgeKind.CALL),
            Edge(source="fetch", target="hop1", kind=EdgeKind.CALL),
            Edge(source="hop1", target="hop2", kind=EdgeKind.CALL),
            Edge(source="hop2", target="act", kind=EdgeKind.CALL),
        ],
    )
    graph = build_graph(result)
    boundaries = detect_boundaries(graph, Config())
    findings = run_rules(graph, enumerate_taint_paths(graph, boundaries), boundaries)
    cd = [f for f in findings if f.sink_id == "act"]
    assert [f.rule_id for f in cd] == ["confused-deputy"]
    assert cd[0].path == ["fetch", "hop1", "hop2", "act"]


def test_only_fake_guarded_routes_give_guardrail_only():
    from agent_boundary_scan.rules.engine import run_rules

    result = ExtractionResult(
        nodes=[
            _node("fetch", ["requests.get"]),
            _node("moderation_check"),
            _node("act", ["subprocess.run"]),
        ],
        edges=[
            Edge(source="fetch", target="moderation_check", kind=EdgeKind.CALL),
            Edge(source="moderation_check", target="act", kind=EdgeKind.CALL),
        ],
    )
    graph = build_graph(result)
    boundaries = detect_boundaries(graph, Config())
    findings = run_rules(graph, enumerate_taint_paths(graph, boundaries), boundaries)
    assert [f.rule_id for f in findings if f.sink_id == "act"] == ["guardrail-only"]
