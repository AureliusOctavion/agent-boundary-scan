"""Unit tests for the LangGraph source parser.

Tests are derived from the documented resolution contract in extraction/langgraph.py: which
construction patterns are resolved, that raw calls are recorded as evidence (not classified),
and that dynamic constructs surface as `Unresolved` rather than being dropped.
"""

from agent_boundary_scan.extraction import parse_langgraph_source
from agent_boundary_scan.ir import END_ID, START_ID, EdgeKind, NodeKind


def _write(tmp_path, src):
    p = tmp_path / "graph.py"
    p.write_text(src, encoding="utf-8")
    return p


def test_basic_nodes_edges_and_call_evidence(tmp_path):
    src = '''
from langgraph.graph import StateGraph, START, END

def fetch(state):
    r = requests.get("http://example.com")
    return {"data": r.text}

def act(state):
    subprocess.run(["sh", "-c", state["data"]])
    open("/tmp/out.txt", "w").write(state["data"])
    return state

g = StateGraph(dict)
g.add_node("fetch", fetch)
g.add_node("act", act)
g.add_edge(START, "fetch")
g.add_edge("fetch", "act")
g.add_edge("act", END)
'''
    result = parse_langgraph_source(_write(tmp_path, src))

    ids = {n.id for n in result.nodes}
    assert ids == {"fetch", "act"}
    assert all(n.kind is NodeKind.AGENT for n in result.nodes)

    edges = {(e.source, e.target, e.kind) for e in result.edges}
    assert (START_ID, "fetch", EdgeKind.CALL) in edges
    assert ("fetch", "act", EdgeKind.CALL) in edges
    assert ("act", END_ID, EdgeKind.CALL) in edges

    fetch = next(n for n in result.nodes if n.id == "fetch")
    act = next(n for n in result.nodes if n.id == "act")
    fetch_calls = {c.qualified_name for c in fetch.detected_calls}
    act_calls = {c.qualified_name for c in act.detected_calls}
    assert "requests.get" in fetch_calls
    assert "subprocess.run" in act_calls
    assert "open" in act_calls
    # Extraction records evidence only — no capability assigned yet.
    assert act.capability is None

    # open() write mode is captured as literal detail for the classifier.
    open_ev = next(c for c in act.detected_calls if c.qualified_name == "open")
    assert open_ev.detail == "mode=w"


def test_add_node_without_explicit_name_uses_function_name(tmp_path):
    src = '''
from langgraph.graph import StateGraph
def planner(state):
    return state
g = StateGraph(dict)
g.add_node(planner)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    assert [n.id for n in result.nodes] == ["planner"]


def test_toolnode_creates_tool_children_and_delegation_edges(tmp_path):
    src = '''
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode

def send_email(to, body):
    httpx.post("https://mail.example.com/send", json={"to": to})

def read_db(query):
    return db.execute(query)

g = StateGraph(dict)
g.add_node("tools", ToolNode([send_email, read_db]))
'''
    result = parse_langgraph_source(_write(tmp_path, src))

    by_id = {n.id: n for n in result.nodes}
    assert by_id["tools"].kind is NodeKind.AGENT
    assert by_id["send_email"].kind is NodeKind.TOOL
    assert by_id["read_db"].kind is NodeKind.TOOL

    deleg = {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.DELEGATION}
    assert ("tools", "send_email") in deleg
    assert ("tools", "read_db") in deleg

    assert "httpx.post" in {c.qualified_name for c in by_id["send_email"].detected_calls}


def test_conditional_edges_with_literal_path_map(tmp_path):
    src = '''
from langgraph.graph import StateGraph, END
def route(state):
    return "a"
def a(state): return state
def b(state): return state
g = StateGraph(dict)
g.add_node("a", a)
g.add_node("b", b)
g.add_conditional_edges("a", route, {"go_a": "a", "go_b": "b", "done": END})
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    cond = {(e.source, e.target) for e in result.edges}
    assert ("a", "a") in cond
    assert ("a", "b") in cond
    assert ("a", END_ID) in cond


def test_dynamic_edge_is_unresolved_not_dropped(tmp_path):
    src = '''
from langgraph.graph import StateGraph
def a(state): return state
g = StateGraph(dict)
g.add_node("a", a)
target = "a"
g.add_edge("a", target)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    assert [u.kind for u in result.unresolved] == ["dynamic_edge"]
    # The dynamic edge is not silently added.
    assert result.edges == []


def test_dynamic_node_name_is_unresolved(tmp_path):
    src = '''
from langgraph.graph import StateGraph
def a(state): return state
g = StateGraph(dict)
name = "a"
g.add_node(name, a)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    assert result.nodes == []
    assert [u.kind for u in result.unresolved] == ["dynamic_node_name"]


def test_no_stategraph_yields_empty_result(tmp_path):
    src = "x = 1\ndef f():\n    return 2\n"
    result = parse_langgraph_source(_write(tmp_path, src))
    assert result.nodes == []
    assert result.edges == []
    assert result.unresolved == []


def test_syntax_error_raises_valueerror(tmp_path):
    p = tmp_path / "broken.py"
    p.write_text("def f(:\n    pass\n", encoding="utf-8")
    import pytest

    with pytest.raises(ValueError, match="could not parse"):
        parse_langgraph_source(p)
