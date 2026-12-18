"""Phase 6b core: LangGraph subgraph inlining (D34) and id collisions (D36).

Pipeline tests build ExtractionResults by hand and call `_graph_units`, so each inlining rule
(entries, exits, rewiring, recursion, depth, unknown key, standalone skip, D36 suffix) is checked
apart from any parser. Parser tests check that the Python LangGraph parser records the builder key
of a compiled graph exactly as the defining file tags that builder's nodes.
"""

import textwrap
from pathlib import Path

import pytest

from agent_boundary_scan.extraction import parse_python_source, typescript
from agent_boundary_scan.ir import (
    END_ID,
    START_ID,
    CallEvidence,
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
    Unresolved,
)
from agent_boundary_scan.pipeline import _graph_units, _project_index, scan_path

CALL, DELEGATION, DATA_FLOW = EdgeKind.CALL, EdgeKind.DELEGATION, EdgeKind.DATA_FLOW


def _node(node_id: str, graph: str | None, kind: NodeKind = NodeKind.AGENT, **extra) -> Node:
    file = graph.rsplit(":", 1)[0] if graph else "f.py"
    return Node(id=node_id, kind=kind, name=node_id, graph=graph,
                provenance=Provenance(origin="langgraph", file=file, line=1), **extra)


def _edge(source: str, target: str, graph: str | None, kind: EdgeKind = CALL) -> Edge:
    return Edge(source=source, target=target, kind=kind, graph=graph)


def _units(*extractions: tuple[str, ExtractionResult], root: Path | None = None):
    gaps: list[Unresolved] = []
    units = _graph_units(list(extractions), gaps, root)
    return units, gaps


def _edges(unit: ExtractionResult) -> set[tuple[str, str, EdgeKind]]:
    return {(e.source, e.target, e.kind) for e in unit.edges}


def _unit_with(units, node_id: str) -> ExtractionResult:
    return next(u for u in units if node_id in {n.id for n in u.nodes})


P, K = "p.py:1", "p.py:10"  # parent builder, subgraph builder (one file)


def _parent_and_sub(container: Node, sub_nodes, sub_edges, parent_extra=()):
    parent = [
        _node("fetch", P), container, _node("after", P),
    ]
    edges = [
        _edge(START_ID, "fetch", P), _edge("fetch", container.id, P),
        _edge(container.id, "after", P), _edge("after", END_ID, P), *parent_extra,
    ]
    return ("p.py", ExtractionResult(nodes=[*parent, *sub_nodes], edges=[*edges, *sub_edges]))


# --------------------------------------------------------------------------- container inlining


def test_container_stays_as_pass_through_to_a_namespaced_copy():
    sub_nodes = [_node("a", K), _node("b", K)]
    sub_edges = [_edge(START_ID, "a", K), _edge("a", "b", K), _edge("b", END_ID, K)]
    units, gaps = _units(_parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges))

    assert gaps == []
    assert len(units) == 1  # K inlined once: no standalone unit
    unit = units[0]
    by_id = {n.id: n for n in unit.nodes}
    assert set(by_id) == {"fetch", "sub", "after", "sub/a", "sub/b"}
    assert by_id["sub/a"].name == "a"  # name kept: classification uses it
    assert by_id["sub/a"].graph == P
    # The container stays (its flags still apply): in -> sub -> entries; exits -> its successors.
    assert _edges(unit) == {
        (START_ID, "fetch", CALL), ("fetch", "sub", CALL), ("sub", "sub/a", CALL),
        ("sub/a", "sub/b", CALL), ("sub/b", "after", CALL), ("after", END_ID, CALL),
    }


def test_copy_is_deep_and_originals_untouched():
    original = _node("a", K, detected_calls=[])
    sub_edges = [_edge(START_ID, "a", K), _edge("a", END_ID, K)]
    extraction = _parent_and_sub(_node("sub", P, subgraph=K), [original], sub_edges)
    units, _ = _units(extraction)
    copy = next(n for n in units[0].nodes if n.id == "sub/a")
    assert copy is not original and original.id == "a" and original.graph == K


def test_entries_without_start_edge_and_conservative_exits():
    # No START edge: entries are the builder's nodes nothing calls or delegates to ("a").
    # Exits: sources of END edges ("b") plus agents with no outgoing CALL ("c").
    sub_nodes = [_node("a", K), _node("b", K), _node("c", K),
                 _node("tool", K, kind=NodeKind.TOOL)]
    sub_edges = [_edge("a", "b", K), _edge("a", "c", K), _edge("b", END_ID, K),
                 _edge("a", "tool", K, DELEGATION)]
    units, _ = _units(_parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges))
    edges = _edges(units[0])
    assert ("sub", "sub/a", CALL) in edges
    assert ("sub", "sub/tool", CALL) not in edges  # a delegated-to tool is not an entry
    assert {("sub/b", "after", CALL), ("sub/c", "after", CALL)} <= edges
    assert ("sub/a", "after", CALL) not in edges


def test_nothing_goes_back_into_the_container():
    sub_nodes = [_node("a", K)]
    sub_edges = [_edge(START_ID, "a", K), _edge("a", END_ID, K)]
    units, _ = _units(_parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges))
    into = {e.source for e in units[0].edges if e.target == "sub"}
    out_of = {e.target for e in units[0].edges if e.source == "sub"}
    assert into == {"fetch"} and out_of == {"sub/a"}  # no cycle, no edge left to "after"


def test_tools_reached_by_delegation_from_another_graph_tag_come_along():
    # A tool node of the file's own graph (graph None) its agent delegates to is part of K.
    sub_nodes = [_node("a", K), _node("shell", None, kind=NodeKind.TOOL)]
    sub_edges = [_edge(START_ID, "a", K), _edge("a", END_ID, K),
                 _edge("a", "shell", None, DELEGATION)]
    units, _ = _units(_parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges))
    unit = _unit_with(units, "sub/a")
    assert "sub/shell" in {n.id for n in unit.nodes}
    assert ("sub/a", "sub/shell", DELEGATION) in _edges(unit)


# --------------------------------------------------------------------------- body invocation


def test_body_invocation_delegates_and_returns():
    sub_nodes = [_node("a", K), _node("b", K)]
    sub_edges = [_edge(START_ID, "a", K), _edge("a", "b", K), _edge("b", END_ID, K)]
    caller = _node("call", P, invokes_subgraphs=[K])
    units, gaps = _units(_parent_and_sub(caller, sub_nodes, sub_edges))
    assert gaps == []
    assert len(units) == 1  # invocation counts as inlined for the standalone skip
    edges = _edges(units[0])
    assert {"call", "call/a", "call/b"} <= {n.id for n in units[0].nodes}
    assert ("call", "call/a", DELEGATION) in edges
    assert ("call/b", "call", DATA_FLOW) in edges
    assert ("fetch", "call", CALL) in edges and ("call", "after", CALL) in edges


# --------------------------------------------------------------------------- recursion and depth


def test_nested_subgraphs_get_nested_ids():
    k2 = "p.py:20"
    sub_nodes = [_node("inner", K, subgraph=k2), _node("leaf", k2)]
    sub_edges = [_edge(START_ID, "inner", K), _edge("inner", END_ID, K),
                 _edge(START_ID, "leaf", k2), _edge("leaf", END_ID, k2)]
    units, gaps = _units(_parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges))
    assert gaps == []
    assert len(units) == 1
    assert {("sub", "sub/inner", CALL), ("sub/inner", "sub/inner/leaf", CALL),
            ("sub/inner/leaf", "after", CALL)} <= _edges(units[0])


def test_a_graph_containing_itself_is_reported_at_once():
    nodes = [_node("fetch", P), _node("again", P, subgraph=P)]
    edges = [_edge(START_ID, "fetch", P), _edge("fetch", "again", P)]
    units, gaps = _units(("p.py", ExtractionResult(nodes=nodes, edges=edges)))
    assert [g.detail for g in gaps] == [f"again: recursive subgraph {P}"]
    assert {n.id for n in units[0].nodes} == {"fetch", "again"}  # kept, empty


def test_mutual_recursion_is_reported_and_both_graphs_kept():
    a, b = "a.py:1", "b.py:1"
    ext_a = ("a.py", ExtractionResult(nodes=[_node("x", a), _node("to_b", a, subgraph=b)],
                                      edges=[_edge(START_ID, "x", a), _edge("x", "to_b", a)]))
    ext_b = ("b.py", ExtractionResult(nodes=[_node("y", b), _node("to_a", b, subgraph=a)],
                                      edges=[_edge(START_ID, "y", b), _edge("y", "to_a", b)]))
    units, gaps = _units(ext_a, ext_b)
    # Each copy is cut by recursion, so neither counts as covered: both units stay (duplicates
    # beat losses).
    assert [{n.id for n in u.nodes} for u in units] == [
        {"x", "to_b", "to_b/y", "to_b/to_a"}, {"y", "to_a", "to_a/x", "to_a/to_b"},
    ]
    assert sorted(g.detail for g in gaps) == [
        f"to_a/to_b: recursive subgraph {b}", f"to_b/to_a: recursive subgraph {a}",
    ]


def test_depth_limit_inlines_eight_levels_and_reports_the_ninth():
    keys = [f"d.py:{i}" for i in range(11)]
    nodes, edges = [], []
    for i, key in enumerate(keys):
        if i < len(keys) - 1:
            nodes.append(_node("n", key, subgraph=keys[i + 1]))
        else:
            nodes.append(_node("leaf", key))
        name = nodes[-1].id
        edges += [_edge(START_ID, name, key), _edge(name, END_ID, key)]
    units, gaps = _units(("d.py", ExtractionResult(nodes=nodes, edges=edges)))
    deepest = "/".join(["n"] * 9)  # the container at depth 8, kept empty
    first = _unit_with(units, deepest)
    assert {n.id for n in first.nodes} == {"/".join(["n"] * i) for i in range(1, 10)}
    # Every copy in the first unit is cut by the depth limit, so the builders inside it keep
    # their own units: d.py:1 is cut too (10 levels below it), d.py:2 is not.
    assert [g.detail for g in gaps] == [f"{deepest}: subgraph nesting deeper than 8"] * 2
    assert len(units) == 3
    assert any("leaf" in n.id for u in units for n in u.nodes)


def test_unknown_key_is_reported_and_container_kept():
    units, gaps = _units(_parent_and_sub(_node("sub", P, subgraph="gone.py:3"), [], []))
    assert [(g.kind, g.detail) for g in gaps] == [
        ("unresolved_node_action", "sub: compiled subgraph gone.py:3 not found")
    ]
    assert "sub" in {n.id for n in units[0].nodes}


# --------------------------------------------------------------------------- standalone skip


def test_joined_subgraph_unit_is_kept():
    # An edge of K names a node only P declares: union-find joins K's group with P's. Both stay in
    # one unit that is analyzed as is (with K also inlined into the container).
    sub_nodes = [_node("a", K)]
    sub_edges = [_edge(START_ID, "a", K), _edge("a", "fetch", K)]
    units, _ = _units(_parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges))
    # K is already in the unit: N is wired to K's own nodes, nothing is copied.
    assert len(units) == 1
    assert {n.id for n in units[0].nodes} == {"a", "sub", "fetch", "after"}
    assert {("sub", "a", CALL), ("a", "fetch", CALL)} <= _edges(units[0])


def test_subgraph_not_inlined_anywhere_is_analyzed_alone():
    sub_nodes = [_node("a", K)]
    sub_edges = [_edge(START_ID, "a", K)]
    units, _ = _units(_parent_and_sub(_node("sub", P), sub_nodes, sub_edges))
    assert len(units) == 2


# --------------------------------------------------------------------------- D36


def test_collision_gets_file_suffix_relative_to_root(tmp_path):
    k = f"{tmp_path}/agents/research.py:4"
    parent = [_node("fetch", P), _node("research", P, subgraph=k), _node("research/search", P)]
    parent_edges = [_edge(START_ID, "fetch", P), _edge("fetch", "research", P),
                    _edge("fetch", "research/search", P)]
    sub = ExtractionResult(nodes=[_node("search", k)],
                           edges=[_edge(START_ID, "search", k), _edge("search", END_ID, k)])
    units, gaps = _units(("p.py", ExtractionResult(nodes=parent, edges=parent_edges)),
                         (k.rsplit(":", 1)[0], sub), root=tmp_path)
    ids = {n.id for n in _unit_with(units, "fetch").nodes}
    assert {"research/search", "research/search@agents/research.py"} <= ids
    assert gaps == []


def test_inlining_is_deterministic():
    def run():
        sub_nodes = [_node("b", K), _node("a", K)]
        sub_edges = [_edge(START_ID, "a", K), _edge(START_ID, "b", K),
                     _edge("a", END_ID, K), _edge("b", END_ID, K)]
        units, _ = _units(_parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges))
        return [u.model_dump_json() for u in units]

    assert run() == run()


# --------------------------------------------------------------------------- Python parser

_HEAD = """\
import subprocess

import requests
from langgraph.graph import END, START, StateGraph


def fetch(state):
    return {"cmd": requests.get(state["url"]).text}


def run(state):
    subprocess.run(state["cmd"], shell=True)
    return state
"""


def _write(root: Path, files: dict[str, str]) -> Path:
    for rel, source in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(_HEAD + textwrap.dedent(source), encoding="utf-8")
    return root


def _parse(root: Path, rel: str) -> ExtractionResult:
    return parse_python_source(root / rel, _project_index(root))


def _builder_key(result: ExtractionResult, node_id: str) -> str:
    return next(n.graph for n in result.nodes if n.id == node_id)


def test_parser_same_file_subgraph_key_matches_builder_tag(tmp_path):
    _write(tmp_path, {"app.py": """
        sub = StateGraph(dict)
        sub.add_node("run", run)
        sub_graph = sub.compile()
        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("inner", sub_graph)
        g.add_node("inline", sub.compile())
    """})
    result = _parse(tmp_path, "app.py")
    by_id = {n.id: n for n in result.nodes}
    assert by_id["inner"].subgraph == by_id["inline"].subgraph == _builder_key(result, "run")
    assert [u for u in result.unresolved if u.kind == "unresolved_node_action"] == []


def test_parser_body_invocations_direct_helper_inline_and_tool(tmp_path):
    _write(tmp_path, {"app.py": """
        from langchain_core.tools import tool

        sub = StateGraph(dict)
        sub.add_node("run", run)
        sub_graph = sub.compile()

        def helper(state):
            return sub_graph.invoke(state)

        def direct(state):
            return sub_graph.ainvoke(state)

        def via_helper(state):
            return helper(state)

        def inline(state):
            return sub.compile().stream(state)

        @tool
        def research(q: str) -> str:
            return sub_graph.invoke({"q": q})

        def agent(state):
            return llm.bind_tools([research]).invoke(state)

        g = StateGraph(dict)
        g.add_node("direct", direct)
        g.add_node("via_helper", via_helper)
        g.add_node("inline", inline)
        g.add_node("agent", agent)
    """})
    result = _parse(tmp_path, "app.py")
    key = _builder_key(result, "run")
    by_id = {n.id: n for n in result.nodes}
    for node_id in ("direct", "via_helper", "inline", "research"):
        assert by_id[node_id].invokes_subgraphs == [key], node_id
    assert by_id["agent"].invokes_subgraphs == []  # `llm` is not a compiled graph


def test_parser_invocation_with_unknown_key_is_reported(tmp_path):
    _write(tmp_path, {"app.py": """
        sub_graph = make_builder().compile()

        def call(state):
            return sub_graph.invoke(state)

        g = StateGraph(dict)
        g.add_node("call", call)
    """})
    result = _parse(tmp_path, "app.py")
    assert [u.detail for u in result.unresolved if u.kind == "unresolved_node_action"] == [
        "call: invokes compiled subgraph sub_graph"
    ]
    assert next(n for n in result.nodes if n.id == "call").invokes_subgraphs == []


def test_parser_prebuilt_agents_are_not_compiled_graphs(tmp_path):
    _write(tmp_path, {"app.py": """
        from langgraph.prebuilt import create_react_agent

        worker = create_react_agent(model, [run])

        def call(state):
            return worker.invoke(state)

        g = StateGraph(dict)
        g.add_node("call", call)
    """})
    result = _parse(tmp_path, "app.py")
    assert next(n for n in result.nodes if n.id == "call").invokes_subgraphs == []
    assert [u for u in result.unresolved if u.kind == "unresolved_node_action"] == []


def test_parser_imported_graph_by_name_and_module_attribute(tmp_path):
    _write(tmp_path, {
        "graphs.py": """
            b = StateGraph(dict)
            b.add_node("run", run)
            research_graph = b.compile()
        """,
        "main.py": """
            import graphs
            from graphs import research_graph

            def call(state):
                return graphs.research_graph.invoke(state)

            g = StateGraph(dict)
            g.add_node("fetch", fetch)
            g.add_node("sub", research_graph)
            g.add_node("call", call)
        """,
    })
    key = _builder_key(_parse(tmp_path, "graphs.py"), "run")
    by_id = {n.id: n for n in _parse(tmp_path, "main.py").nodes}
    assert by_id["sub"].subgraph == key
    assert by_id["call"].invokes_subgraphs == [key]


def test_scan_end_to_end_invocation_reaches_subgraph_sink(tmp_path):
    _write(tmp_path, {"app.py": """
        sub = StateGraph(dict)
        sub.add_node("run", run)
        sub.add_edge(START, "run")
        sub_graph = sub.compile()

        def research(state):
            return sub_graph.invoke(state)

        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("research", research)
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "research")
    """})
    result = scan_path(tmp_path)
    paths = {tuple(f.path) for f in result.findings if f.rule_id == "confused-deputy"}
    assert ("fetch", "research", "research/run") in paths
    # The subgraph is inlined, so its standalone unit (with bare "run") is not analyzed twice.
    assert not any("run" in f.nodes_involved for f in result.findings)


# --------------------------------------------------------------------------- integration fixes


def test_not_found_gap_shows_key_relative_to_root(tmp_path):
    key = f"{tmp_path}/pkg/gone.py:3"
    units, gaps = _units(_parent_and_sub(_node("sub", P, subgraph=key), [], []), root=tmp_path)
    assert [g.detail for g in gaps] == ["sub: compiled subgraph pkg/gone.py:3 not found"]
    assert str(tmp_path) not in gaps[0].detail


def test_scan_gap_details_hold_no_absolute_path(tmp_path):
    # Directory scans skip test code, so the subgraph is not found; its key is shown relative.
    _write(tmp_path, {
        "tests/test_graphs.py": """
            sub = StateGraph(dict)
            sub.add_node("run", run)
            sub_graph = sub.compile()
        """,
        "main.py": """
            from tests.test_graphs import sub_graph

            g = StateGraph(dict)
            g.add_node("fetch", fetch)
            g.add_node("act", sub_graph)
            g.add_edge(START, "fetch")
            g.add_edge("fetch", "act")
        """,
    })
    details = [u.detail for u in scan_path(tmp_path).unresolved]
    assert any(d.startswith("act: compiled subgraph tests/test_graphs.py:") for d in details)
    assert not any(str(tmp_path) in d for d in details)


def _single_file_scan(target: Path) -> tuple[set[tuple[str, ...]], list[str]]:
    result = scan_path(target)
    paths = {tuple(f.path) for f in result.findings if f.rule_id == "confused-deputy"}
    return paths, [u.detail for u in result.unresolved]


def test_single_file_scan_inlines_an_imported_python_subgraph(tmp_path):
    # D2: a single-file scan reaches its directory; the subgraph's file is extracted on demand,
    # recursively, for its content only (its own nodes are never a unit of their own).
    _write(tmp_path, {
        "deep.py": """
            d = StateGraph(dict)
            d.add_node("run", run)
            d.add_edge(START, "run")
            deep_graph = d.compile()
        """,
        "ops.py": """
            from deep import deep_graph

            b = StateGraph(dict)
            b.add_node("inner", deep_graph)
            b.add_edge(START, "inner")
            ops_graph = b.compile()
        """,
        "main.py": """
            from ops import ops_graph

            g = StateGraph(dict)
            g.add_node("fetch", fetch)
            g.add_node("ops", ops_graph)
            g.add_edge(START, "fetch")
            g.add_edge("fetch", "ops")
        """,
    })
    paths, gaps = _single_file_scan(tmp_path / "main.py")
    assert ("fetch", "ops", "ops/inner", "ops/inner/run") in paths
    assert not any("not found" in g for g in gaps)
    assert all(p[0] == "fetch" for p in paths)  # nothing analyzed from ops.py / deep.py alone


@pytest.mark.skipif(not typescript.available(), reason="needs the ts extra")
def test_single_file_scan_inlines_an_imported_ts_subgraph():
    root = Path(__file__).parent.parent / "fixtures" / "vulnerable" / "langgraph_subgraph_ts"
    paths, gaps = _single_file_scan(root / "agent.ts")
    assert any(p[-1].startswith("ops/") for p in paths), paths
    assert not any("not found" in g for g in gaps)


# --------------------------------------------------------------------------- review fixes (6b)


def _scan_paths(target: Path, config=None) -> tuple[set[tuple[str, ...]], list[str]]:
    result = scan_path(target, config)
    paths = {tuple(f.path) for f in result.findings if f.rule_id == "confused-deputy"}
    return paths, [u.detail for u in result.unresolved]


_SUB = """
        sub = StateGraph(dict)
        sub.add_node("run", run)
        sub.add_edge(START, "run")
        sub.add_edge("run", END)
        sub_graph = sub.compile()
"""


def test_a_interrupt_on_the_container_still_applies(tmp_path):
    _write(tmp_path, {"app.py": _SUB + """
        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("sub", sub_graph)
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "sub")
        app = g.compile(interrupt_before=["sub"])
    """})
    paths, _ = _scan_paths(tmp_path / "app.py")
    assert paths == set()


def test_a_override_naming_the_container_still_applies(tmp_path):
    from agent_boundary_scan.config import Config

    _write(tmp_path, {"app.py": _SUB + """
        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("sub", sub_graph)
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "sub")
    """})
    result = scan_path(tmp_path / "app.py", Config(trusted_boundaries=["sub"]))
    assert [f for f in result.findings if f.rule_id == "confused-deputy"] == []
    assert any(f.suppressed_by == ["sub"] for f in result.suppressed)


def test_a_empty_subgraph_is_a_pass_through_without_gap(tmp_path):
    _write(tmp_path, {"app.py": """
        se = StateGraph(dict)
        se.add_edge(START, END)
        passthrough = se.compile()
        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("pt", passthrough)
        g.add_node("run", run)
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "pt")
        g.add_edge("pt", "run")
    """})
    paths, gaps = _scan_paths(tmp_path / "app.py")
    assert ("fetch", "pt", "run") in paths
    assert gaps == []


def test_a_container_outgoing_edge_kinds_are_kept():
    # Survivor 2: the exits take over N's outgoing edges with their own kinds.
    sub_nodes = [_node("a", K)]
    sub_edges = [_edge(START_ID, "a", K), _edge("a", END_ID, K)]
    extra = [_edge("sub", "tool", P, DELEGATION)]
    extraction = _parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges, extra)
    extraction[1].nodes.append(_node("tool", P, kind=NodeKind.TOOL))
    units, _ = _units(extraction)
    edges = _edges(units[0])
    assert ("sub/a", "tool", DELEGATION) in edges
    assert ("sub", "tool", DELEGATION) not in edges


def test_every_start_target_is_an_entry():
    # Survivor 1.
    sub_nodes = [_node("a", K), _node("b", K)]
    sub_edges = [_edge(START_ID, "a", K), _edge(START_ID, "b", K),
                 _edge("a", END_ID, K), _edge("b", END_ID, K)]
    units, _ = _units(_parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges))
    assert {("sub", "sub/a", CALL), ("sub", "sub/b", CALL)} <= _edges(units[0])


def test_a_cycle_without_start_or_end_enters_and_exits_everywhere():
    # Survivors 3 and 5: no START edge and every node is called -> all are entries; every node
    # routes on and none reaches END -> all are exits.
    sub_nodes = [_node("a", K), _node("b", K)]
    sub_edges = [_edge("a", "b", K), _edge("b", "a", K)]
    units, _ = _units(_parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges))
    edges = _edges(units[0])
    assert {("sub", "sub/a", CALL), ("sub", "sub/b", CALL)} <= edges
    assert {("sub/a", "after", CALL), ("sub/b", "after", CALL)} <= edges


def test_a_data_flow_into_a_node_does_not_make_it_called():
    # Survivor 4.
    sub_nodes = [_node("a", K), _node("b", K)]
    sub_edges = [_edge("a", "b", K), _edge("b", "a", K, DATA_FLOW)]
    units, _ = _units(_parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges))
    edges = _edges(units[0])
    assert ("sub", "sub/a", CALL) in edges and ("sub", "sub/b", CALL) not in edges


def test_recursion_below_the_first_level_is_recursion_not_depth():
    # Survivor 6: A uses B, B uses B.
    k2 = "p.py:20"
    sub_nodes = [_node("x", K, subgraph=k2), _node("y", k2, subgraph=k2)]
    sub_edges = [_edge(START_ID, "x", K), _edge(START_ID, "y", k2)]
    _, gaps = _units(_parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges))
    details = [g.detail for g in gaps]
    assert "sub/x/y: recursive subgraph p.py:20" in details
    assert not any("deeper" in d for d in details)


def test_a_joined_unit_is_kept_even_when_its_builder_is_inlined_elsewhere():
    # Survivor 7: K's group is joined with Q's (an edge of K names Q's node); K is also a
    # subgraph of P in another file. The joined unit still holds Q, so it is analyzed.
    q = "k.py:30"
    k = "k.py:10"
    ext_k = ("k.py", ExtractionResult(
        nodes=[_node("a", k), _node("q", q)],
        edges=[_edge(START_ID, "a", k), _edge("a", "q", k), _edge(START_ID, "q", q)],
    ))
    ext_p = ("p.py", ExtractionResult(
        nodes=[_node("fetch", P), _node("sub", P, subgraph=k)],
        edges=[_edge(START_ID, "fetch", P), _edge("fetch", "sub", P)],
    ))
    units, _ = _units(ext_k, ext_p)
    assert any({"a", "q"} <= {n.id for n in u.nodes} for u in units)


def test_copies_share_no_state_with_the_original():
    # Survivor 8: classification writes to nodes; a copy must not alias the original's lists.
    original = _node("a", K)
    sub_edges = [_edge(START_ID, "a", K), _edge("a", END_ID, K)]
    units, _ = _units(_parent_and_sub(_node("sub", P, subgraph=K), [original], sub_edges))
    copy = next(n for n in units[0].nodes if n.id == "sub/a")
    copy.detected_calls.append(CallEvidence(qualified_name="os.system"))
    copy.classification_evidence.append("x")
    assert original.detected_calls == [] and original.classification_evidence == []


def test_content_closure_does_not_follow_call_edges():
    # Survivor 9: a file-level CALL edge out of K's node is not K's content.
    sub_nodes = [_node("a", K), _node("z", None)]
    sub_edges = [_edge(START_ID, "a", K), _edge("a", END_ID, K), _edge("a", "z", None)]
    units, _ = _units(_parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges))
    assert "sub/z" not in {n.id for u in units for n in u.nodes}


def test_e_a_joined_builder_is_wired_not_copied(tmp_path):
    # `Command(graph=Command.PARENT, goto="done")` joins the subgraph with its parent's unit.
    _write(tmp_path, {"app.py": """
        from langgraph.types import Command

        def step(state):
            t = requests.get(state["u"]).text
            if t:
                return Command(goto="done", graph=Command.PARENT)
            return {"cmd": t}

        def done(state):
            return state

        inner = StateGraph(dict)
        inner.add_node("step", step)
        inner.add_node("run", run)
        inner.add_edge(START, "step")
        inner.add_edge("step", "run")
        sub_graph = inner.compile()

        outer = StateGraph(dict)
        outer.add_node("sub", sub_graph)
        outer.add_node("done", done)
        outer.add_edge(START, "sub")
        outer.add_edge("done", END)
    """})
    result = scan_path(tmp_path / "app.py")
    paths = {tuple(f.path) for f in result.findings if f.rule_id == "confused-deputy"}
    assert ("step", "run") in paths
    assert not any("/" in n for p in paths for n in p)  # nothing copied
    assert [u for u in result.unresolved if u.kind == "undeclared_node"] == []


def test_e_an_undeclared_end_naming_a_parent_node_keeps_its_id():
    k = "k.py:1"
    ext_k = ("k.py", ExtractionResult(
        nodes=[_node("a", k)],
        edges=[_edge(START_ID, "a", k), _edge("a", "after", k), _edge("a", "nowhere", k)],
    ))
    ext_p = ("p.py", ExtractionResult(
        nodes=[_node("fetch", P), _node("sub", P, subgraph=k), _node("after", P)],
        edges=[_edge(START_ID, "fetch", P), _edge("fetch", "sub", P)],
    ))
    units, _ = _units(ext_k, ext_p)
    edges = _edges(_unit_with(units, "fetch"))
    assert ("sub/a", "after", CALL) in edges
    assert ("sub/a", "sub/nowhere", CALL) in edges


def test_d_mutual_invocation_keeps_the_unit_holding_the_finding(tmp_path):
    _write(tmp_path, {"m.py": """
        def to_b(state):
            return gb.invoke(state)

        def to_a(state):
            return ga.invoke(state)

        ba = StateGraph(dict)
        ba.add_node("run", run)
        ba.add_node("to_b", to_b)
        ba.add_edge(START, "run")
        ba.add_edge("run", "to_b")
        ga = ba.compile()

        bb = StateGraph(dict)
        bb.add_node("fetch", fetch)
        bb.add_node("to_a", to_a)
        bb.add_edge(START, "fetch")
        bb.add_edge("fetch", "to_a")
        gb = bb.compile()
    """})
    paths, _ = _scan_paths(tmp_path / "m.py")
    assert ("fetch", "to_a", "to_a/run") in paths


def test_f_wide_nesting_stops_at_the_node_budget(tmp_path):
    import time

    lines = ["b9 = StateGraph(dict)", "b9.add_node('run', run)", "b9.add_edge(START, 'run')",
             "c9 = b9.compile()"]
    for level in range(8, -1, -1):
        lines.append(f"b{level} = StateGraph(dict)")
        for i in range(4):
            lines += [f"b{level}.add_node('n{i}', c{level + 1})",
                      f"b{level}.add_edge(START, 'n{i}')"]
        lines.append(f"c{level} = b{level}.compile()")
    _write(tmp_path, {"w.py": "\n".join(lines) + "\n"})
    started = time.monotonic()
    result = scan_path(tmp_path / "w.py")
    assert time.monotonic() - started < 30
    assert any("subgraph inlining stopped at 5000 copied nodes" in u.detail
               for u in result.unresolved)


def test_f_node_budget_counts_per_unit():
    from agent_boundary_scan import pipeline

    sub_nodes = [_node(f"a{i}", K) for i in range(3)]
    sub_edges = [_edge(START_ID, f"a{i}", K) for i in range(3)]
    old = pipeline._MAX_INLINED_NODES
    pipeline._MAX_INLINED_NODES = 2
    try:
        units, gaps = _units(_parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges))
    finally:
        pipeline._MAX_INLINED_NODES = old
    assert [g.detail for g in gaps] == ["sub: subgraph inlining stopped at 2 copied nodes"]
    assert len(units) == 2  # not inlined: K keeps its own unit, sub its original edges
    assert ("sub", "after", CALL) in _edges(_unit_with(units, "sub"))


# --------------------------------------------------------------------------- on demand


def test_on_demand_refuses_scanned_files_and_files_outside_reach(tmp_path):
    from agent_boundary_scan.config import Config
    from agent_boundary_scan.pipeline import _OnDemand

    _write(tmp_path, {"app/main.py": "", "app/ops.py": "", "elsewhere.py": ""})
    main, ops = tmp_path / "app/main.py", tmp_path / "app/ops.py"
    outside = tmp_path / "elsewhere.py"
    od = _OnDemand(main, Config(), _project_index(main), None, {main.resolve()})
    assert od.extract(str(main)) is None  # survivor 12: scanned already
    assert od.extract(str(outside)) is None  # survivor 10: outside the import reach
    first = od.extract(str(ops))
    assert first is not None and od.extract(str(ops)) is first  # survivor 13: cached


@pytest.mark.skipif(not typescript.available(), reason="needs the ts extra")
def test_on_demand_refuses_js_outside_reach(tmp_path):
    from agent_boundary_scan.config import Config
    from agent_boundary_scan.pipeline import _js_project, _OnDemand

    (tmp_path / "app").mkdir()
    for rel in ("app/main.ts", "app/ops.ts", "elsewhere.ts"):
        (tmp_path / rel).write_text("export const x = 1;\n", encoding="utf-8")
    main = tmp_path / "app/main.ts"
    od = _OnDemand(main, Config(), _project_index(main), _js_project(main), {main.resolve()})
    assert od.extract(str(tmp_path / "elsewhere.ts")) is None  # survivor 11
    assert od.extract(str(tmp_path / "app/ops.ts")) is not None


def test_a_missing_file_is_fetched_once():
    # Survivor 14: two containers naming the same unscanned file fetch it once.
    calls: list[str] = []

    def fetch(file: str):
        calls.append(file)
        return None

    gaps: list[Unresolved] = []
    nodes = [_node("x", P, subgraph="o.py:1"), _node("y", P, subgraph="o.py:9")]
    _graph_units([("p.py", ExtractionResult(nodes=nodes))], gaps, None, fetch)
    assert calls == ["o.py"]


# --------------------------------------------------------------------------- parser fixes


def test_b_a_builder_compiled_with_and_without_an_interrupt_is_a_path(tmp_path):
    _write(tmp_path, {"app.py": """
        inner = StateGraph(dict)
        inner.add_node("run", run)
        inner.add_edge(START, "run")
        safe = inner.compile(interrupt_before=["run"])
        unsafe = inner.compile()

        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("sub", unsafe)
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "sub")
    """})
    paths, _ = _scan_paths(tmp_path / "app.py")
    assert ("fetch", "sub", "sub/run") in paths


def test_b_interrupt_kept_when_every_compile_pauses_there():
    from agent_boundary_scan.extraction.langgraph import _paused_everywhere

    assert _paused_everywhere([{"run", "x"}, {"run"}]) == {"run"}
    assert _paused_everywhere([{"run"}, {"*"}]) == {"run"}  # "*" includes everything
    assert _paused_everywhere([{"run"}, set()]) == set()
    assert _paused_everywhere([{"run"}]) == {"run"}


def test_c_a_graph_returned_by_a_function(tmp_path):
    _write(tmp_path, {"app.py": """
        def build_graph():
            b = StateGraph(dict)
            b.add_node("run", run)
            b.add_edge(START, "run")
            return b.compile()

        graph = build_graph()

        def research(state):
            return graph.invoke(state)

        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("ops", graph)
        g.add_node("inline", build_graph())
        g.add_node("research", research)
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "ops")
        g.add_edge("fetch", "inline")
        g.add_edge("fetch", "research")
    """})
    result = _parse(tmp_path, "app.py")
    key = _builder_key(result, "run")
    by_id = {n.id: n for n in result.nodes}
    assert by_id["ops"].subgraph == by_id["inline"].subgraph == key
    assert by_id["research"].invokes_subgraphs == [key]
    paths, gaps = _scan_paths(tmp_path / "app.py")
    assert {("fetch", "ops", "ops/run"), ("fetch", "research", "research/run")} <= paths
    assert not any("compiled subgraph" in g for g in gaps)


def test_c_an_imported_factory_resolves(tmp_path):
    _write(tmp_path, {
        "graphs.py": """
            def build_graph():
                b = StateGraph(dict)
                b.add_node("run", run)
                return b.compile()
        """,
        "main.py": """
            from graphs import build_graph

            ops = build_graph()
            g = StateGraph(dict)
            g.add_node("ops", ops)
        """,
    })
    key = _builder_key(_parse(tmp_path, "graphs.py"), "run")
    assert next(n for n in _parse(tmp_path, "main.py").nodes if n.id == "ops").subgraph == key


def test_c_a_factory_with_an_unknown_key_is_a_gap(tmp_path):
    _write(tmp_path, {"app.py": """
        def build_graph(builder):
            return builder.compile()

        def maybe(flag):
            if flag:
                return make().compile()
            return None

        graph = build_graph(make())
        other = maybe(True)

        def research(state):
            return graph.invoke(state)

        g = StateGraph(dict)
        g.add_node("ops", other)
        g.add_node("research", research)
    """})
    details = [u.detail for u in _parse(tmp_path, "app.py").unresolved
               if u.kind == "unresolved_node_action"]
    assert details == ["ops: compiled subgraph other", "research: invokes compiled subgraph graph"]


def test_py_re_exported_compiled_graph_resolves(tmp_path):
    # Survivor 15.
    _write(tmp_path, {
        "pkg/__init__.py": "from pkg.graphs import research_graph\n",
        "pkg/graphs.py": """
            b = StateGraph(dict)
            b.add_node("run", run)
            research_graph = b.compile()
        """,
        "main.py": """
            from pkg import research_graph

            g = StateGraph(dict)
            g.add_node("sub", research_graph)
        """,
    })
    key = _builder_key(_parse(tmp_path, "pkg/graphs.py"), "run")
    assert next(n for n in _parse(tmp_path, "main.py").nodes if n.id == "sub").subgraph == key


def test_py_the_latest_assignment_before_the_use_wins(tmp_path):
    # Survivors 16, 17 and 19 (an annotated assignment counts).
    _write(tmp_path, {"app.py": """
        one = StateGraph(dict)
        one.add_node("first", run)
        two = StateGraph(dict)
        two.add_node("second", run)
        three = StateGraph(dict)
        three.add_node("third", run)

        sub_graph = one.compile()
        sub_graph: object = two.compile()
        g = StateGraph(dict)
        g.add_node("x", sub_graph)
        sub_graph = three.compile()
    """})
    result = _parse(tmp_path, "app.py")
    assert next(n for n in result.nodes if n.id == "x").subgraph == _builder_key(result, "second")


def test_py_a_parameter_shadows_the_module_graph(tmp_path):
    # Survivor 18: the parameter is not the module's compiled graph.
    _write(tmp_path, {"app.py": """
        sub = StateGraph(dict)
        sub.add_node("run", run)
        sub_graph = sub.compile()

        def call(state, sub_graph=None):
            return sub_graph.invoke(state)

        g = StateGraph(dict)
        g.add_node("call", call)
    """})
    result = _parse(tmp_path, "app.py")
    assert next(n for n in result.nodes if n.id == "call").invokes_subgraphs == []


def test_py_an_imported_helper_resolves_in_its_own_module(tmp_path):
    # Survivor 20.
    _write(tmp_path, {
        "helpers.py": """
            b = StateGraph(dict)
            b.add_node("run", run)
            ops_graph = b.compile()

            def run_ops(state):
                return ops_graph.invoke(state)
        """,
        "main.py": """
            from helpers import run_ops

            def call(state):
                return run_ops(state)

            g = StateGraph(dict)
            g.add_node("call", call)
        """,
    })
    key = _builder_key(_parse(tmp_path, "helpers.py"), "run")
    node = next(n for n in _parse(tmp_path, "main.py").nodes if n.id == "call")
    assert node.invokes_subgraphs == [key]


def test_py_a_name_compiled_only_in_another_function_is_a_gap(tmp_path):
    # Survivor 21.
    _write(tmp_path, {"app.py": """
        def build():
            sub = StateGraph(dict)
            sub_graph = sub.compile()

        def call(state):
            return sub_graph.invoke(state)

        g = StateGraph(dict)
        g.add_node("call", call)
    """})
    details = [u.detail for u in _parse(tmp_path, "app.py").unresolved
               if u.kind == "unresolved_node_action"]
    assert details == ["call: invokes compiled subgraph sub_graph"]


def test_a_dropped_units_gaps_are_not_reported_twice():
    # K's own unit is dropped (inlined cleanly); its "not found" gap is reported by the copy only.
    sub_nodes = [_node("m", K, subgraph="gone.py:1")]
    sub_edges = [_edge(START_ID, "m", K)]
    units, gaps = _units(_parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges))
    assert len(units) == 1
    assert [g.detail for g in gaps] == ["sub/m: compiled subgraph gone.py:1 not found"]


def test_file_level_call_edges_between_content_nodes_are_not_copied():
    # Survivor 9: a CALL edge of the file's own graph (graph None) is not K's routing.
    sub_nodes = [_node("a", K), _node("t", None, kind=NodeKind.TOOL)]
    sub_edges = [_edge(START_ID, "a", K), _edge("a", "t", None, DELEGATION),
                 _edge("t", "a", None)]
    units, _ = _units(_parent_and_sub(_node("sub", P, subgraph=K), sub_nodes, sub_edges))
    edges = _edges(_unit_with(units, "sub/a"))
    assert ("sub/a", "sub/t", DELEGATION) in edges
    assert ("sub/t", "sub/a", CALL) not in edges


def test_c_a_factory_with_a_non_graph_return_has_no_key(tmp_path):
    _write(tmp_path, {"app.py": """
        def build_graph(flag):
            b = StateGraph(dict)
            b.add_node("run", run)
            if flag:
                return b.compile()
            return run

        g = StateGraph(dict)
        g.add_node("ops", build_graph(True))
    """})
    result = _parse(tmp_path, "app.py")
    assert next(n for n in result.nodes if n.id == "ops").subgraph is None
    assert [u.detail for u in result.unresolved if u.kind == "unresolved_node_action"] == [
        "ops: compiled subgraph build_graph(True)"
    ]
