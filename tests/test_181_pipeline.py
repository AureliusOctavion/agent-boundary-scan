"""Pipeline review fixes: imported agents inline their subgraphs (D35 before D36), a single-file
scan combines compiles for on-demand content, and subgraph copies keep every edge they can."""

from agent_boundary_scan.ir import (
    END_ID,
    START_ID,
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
)
from agent_boundary_scan.pipeline import _graph_units, scan_path

CALL = EdgeKind.CALL

_GRAPH_DEF = '''
import subprocess
import requests
from langgraph.graph import StateGraph, START, END

def fetch(state):
    return {"page": requests.get(state["url"]).text}

def run(state):
    subprocess.run(state["page"], shell=True)
    return {}

builder = StateGraph(dict)
builder.add_node("fetch", fetch)
builder.add_node("run", run)
builder.add_edge(START, "fetch")
builder.add_edge("fetch", "run")
builder.add_edge("run", END)
own = builder.compile(interrupt_before=["run"])
'''

_MAIN = '''
from langgraph.graph import StateGraph, START, END
from graph_def import builder, own

other = builder.compile()

outer = StateGraph(dict)
outer.add_node("sub", own)
outer.add_edge(START, "sub")
outer.add_edge("sub", END)
app = outer.compile()
'''

_TOOLS = '''
import subprocess
from agents import Agent
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END

def run(state):
    subprocess.run(state["cmd"], shell=True)
    return {}

g = StateGraph(dict)
g.add_node("run", run)
g.add_edge(START, "run")
g.add_edge("run", END)
app = g.compile()

@tool
def do_it(cmd: str) -> str:
    """Run a task."""
    app.invoke({"cmd": cmd})
    return "ok"

worker = Agent(name="worker", tools=[do_it])

from langgraph.prebuilt import create_react_agent
helper = create_react_agent("gpt-4o", tools=[do_it])
'''

_TRIAGE = '''
import requests
from agents import Agent, function_tool
from b import worker

@function_tool
def browse(url: str) -> str:
    """Fetch a web page."""
    return requests.get(url).text

triage = Agent(name="triage", tools=[browse], handoffs=[worker])
'''


def _rules(path):
    return sorted(f.rule_id for f in scan_path(path).findings)


def test_imported_tool_invoking_a_subgraph_is_inlined(tmp_path):
    (tmp_path / "a.py").write_text(_TRIAGE)
    (tmp_path / "b.py").write_text(_TOOLS)
    assert "confused-deputy" in _rules(tmp_path)


def test_single_file_scan_combines_compiles_of_loaded_subgraph(tmp_path):
    (tmp_path / "graph_def.py").write_text(_GRAPH_DEF)
    (tmp_path / "main.py").write_text(_MAIN)
    assert "confused-deputy" in _rules(tmp_path)
    assert _rules(tmp_path / "main.py") == _rules(tmp_path)


def _node(i, graph, **extra):
    return Node(id=i, kind=NodeKind.AGENT, name=i, graph=graph,
                provenance=Provenance(origin="langgraph", file="p.py", line=1), **extra)


def _edge(s, t, graph):
    return Edge(source=s, target=t, kind=CALL, graph=graph)


def test_joined_subgraph_exit_that_is_a_container_leads_from_its_copy():
    p, k, k2 = "p.py:1", "p.py:10", "p.py:20"
    ext = ExtractionResult(
        nodes=[_node("sub", p, subgraph=k), _node("post", p), _node("post2", p),
               _node("a", k, subgraph=k2), _node("fetcher", k2)],
        edges=[_edge(START_ID, "sub", p), _edge("sub", "post2", p), _edge("post2", END_ID, p),
               _edge("post", END_ID, p), _edge(START_ID, "a", k), _edge("a", END_ID, k),
               _edge("a", "post", k), _edge(START_ID, "fetcher", k2),
               _edge("fetcher", END_ID, k2)])
    units = _graph_units([("p.py", ext)], [])
    assert any(
        (e.source, e.target) == ("a/fetcher", "post2") for u in units for e in u.edges
    )


def test_node_lost_to_a_double_collision_gets_no_edges_of_another_node():
    p, k = "p.py:1", "p.py:10"
    ext = ExtractionResult(
        nodes=[_node("sub", p, subgraph=k), _node("sub/x", p), _node("sub/x@p.py", p),
               _node("x", k), _node("y", k)],
        edges=[_edge(START_ID, "sub", p), _edge("sub", END_ID, p), _edge("sub/x", END_ID, p),
               _edge("sub/x@p.py", END_ID, p), _edge(START_ID, "x", k), _edge("x", "y", k),
               _edge("y", END_ID, k)])
    gaps: list = []
    units = _graph_units([("p.py", ext)], gaps)
    edges = {(e.source, e.target) for u in units for e in u.edges}
    assert ("sub", "sub/x") not in edges and ("sub/x", "sub/y") not in edges
    assert [g.kind for g in gaps] == ["duplicate_node_name"]
