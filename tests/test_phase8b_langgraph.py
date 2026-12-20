"""Phase 8b, LangGraph: D41 (swarm handoffs are never a ReAct tool loop), the langgraph-supervisor
gap (`unmodeled_framework`), and list / tuple path maps of `add_conditional_edges`."""

import json
import textwrap
from pathlib import Path

import pytest

from agent_boundary_scan.extraction import parse_langgraph_source
from agent_boundary_scan.graph.builder import build_graph
from agent_boundary_scan.ir import Edge, EdgeKind, ExtractionResult, Node, NodeKind, Provenance
from agent_boundary_scan.pipeline import scan_path
from agent_boundary_scan.reporting.json_report import render_json
from agent_boundary_scan.reporting.sarif import render_sarif
from agent_boundary_scan.rules.engine import _is_react_tool_loop

_TOOLS = """\
import subprocess

import requests
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent


@tool
def fetch_page(url: str) -> str:
    \"\"\"Fetch a web page.\"\"\"
    return requests.get(url, timeout=10).text


@tool
def run_shell(cmd: str) -> str:
    \"\"\"Run a shell command.\"\"\"
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


@tool
def word_count(text: str) -> int:
    \"\"\"Count words.\"\"\"
    return len(text.split())
"""

_SWARM = _TOOLS + "from langgraph_swarm import create_handoff_tool, create_swarm\n"


def _write(root: Path, files: dict[str, str]) -> Path:
    for rel, source in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(textwrap.dedent(source), encoding="utf-8")
    return root


def _scan(root: Path, files: dict[str, str]):
    return scan_path(_write(root, files))


def _rules(result, rule: str) -> list:
    return [f for f in result.findings if f.rule_id == rule]


def _gaps(result, kind: str) -> list:
    return [u for u in result.unresolved if u.kind == kind]


def _line(path: Path, text: str) -> int:
    return next(i for i, line in enumerate(path.read_text().splitlines(), 1) if text in line)


def _cycles(result) -> list[list[str]]:
    return [sorted(f.nodes_involved) for f in _rules(result, "cyclic-delegation")]


def _calls(extraction) -> set[tuple[str, str]]:
    return {(e.source, e.target) for e in extraction.edges if e.kind is EdgeKind.CALL}


# --------------------------------------------------------------------------- D41


def test_swarm_pair_where_one_agent_has_only_a_handoff_back_is_a_cycle(tmp_path):
    # 1.8 before D41: dropped as `agent <-> ToolNode` (one member with tools, one without).
    result = _scan(tmp_path, {"app.py": _SWARM + """
alice = create_react_agent(m, [run_shell, create_handoff_tool(agent_name="bob")], name="alice")
bob = create_react_agent(m, [create_handoff_tool(agent_name="alice")], name="bob")
"""})
    assert _cycles(result) == [["alice", "bob"]]


def test_swarm_pair_sharing_a_tool_is_a_cycle(tmp_path):
    # 1.8 before D41: dropped as `agent <-> executor` (the two share run_shell).
    result = _scan(tmp_path, {"app.py": _SWARM + """
carol = create_react_agent(m, [run_shell, create_handoff_tool(agent_name="dave")], name="carol")
dave = create_react_agent(m, [run_shell, create_handoff_tool(agent_name="carol")], name="dave")
"""})
    assert _cycles(result) == [["carol", "dave"]]


def test_swarm_handoff_edges_are_marked(tmp_path):
    # Two agents named "bob": the handoff is wired to both (`resolve` adds the second edge).
    path = _write(tmp_path, {"app.py": _SWARM + """
alice = create_react_agent(m, [run_shell, create_handoff_tool(agent_name="bob")], name="alice")
bob1 = create_react_agent(m, [word_count], name="bob")
bob2 = create_react_agent(m, [fetch_page], name="bob")
"""}) / "app.py"
    edges = parse_langgraph_source(path).edges
    handoffs = sorted((e.source, e.target) for e in edges if e.handoff)
    assert handoffs == [("alice", "bob1"), ("alice", "bob2")]
    assert all(e.kind is EdgeKind.CALL for e in edges if e.handoff)
    assert not any(e.handoff for e in edges if e.kind is EdgeKind.DELEGATION)


def test_plain_graph_edges_are_not_handoffs(tmp_path):
    path = _write(tmp_path, {"app.py": """
from langgraph.graph import START, StateGraph

def a(state):
    return state

def b(state):
    return state

g = StateGraph(dict)
g.add_node("a", a)
g.add_node("b", b)
g.add_edge(START, "a")
g.add_edge("a", "b")
g.add_conditional_edges("b", route, {"x": "a"})
"""}) / "app.py"
    assert not any(e.handoff for e in parse_langgraph_source(path).edges)


def _node(node_id: str, kind: NodeKind = NodeKind.AGENT) -> Node:
    return Node(id=node_id, kind=kind, name=node_id, provenance=Provenance(origin="langgraph"))


def _pair_graph(edges: list[Edge]):
    """agent `a` with tool `t`, agent `b` with no tools, joined by `edges`."""
    result = ExtractionResult(
        nodes=[_node("a"), _node("b"), _node("t", NodeKind.TOOL)],
        edges=[Edge(source="a", target="t", kind=EdgeKind.DELEGATION), *edges],
    )
    return build_graph(result)


def test_builder_carries_the_handoff_flag():
    graph = _pair_graph([
        Edge(source="a", target="b", kind=EdgeKind.CALL, handoff=True),
        Edge(source="b", target="a", kind=EdgeKind.CALL),
    ])
    assert graph.edges["a", "b"]["handoff"] is True
    assert graph.edges["b", "a"]["handoff"] is False
    assert graph.edges["t", "a"].get("handoff", False) is False  # the tool's result back-edge


def test_builder_keeps_a_handoff_when_a_plain_edge_repeats_the_pair():
    # A handoff and a `Command(goto=...)` on the same pair are one graph edge, still a handoff,
    # whichever comes first.
    for order in (1, -1):
        graph = _pair_graph([
            Edge(source="a", target="b", kind=EdgeKind.CALL, handoff=True),
            Edge(source="a", target="b", kind=EdgeKind.CALL),
        ][::order])
        assert graph.edges["a", "b"]["handoff"] is True


@pytest.mark.parametrize("forward,back,dropped", [
    (False, False, True),   # the ReAct shape: dropped (D38)
    (True, False, False),   # a handoff a -> b only
    (False, True, False),   # a handoff b -> a only
    (True, True, False),
])
def test_react_filter_keeps_any_pair_with_a_handoff(forward, back, dropped):
    graph = _pair_graph([
        Edge(source="a", target="b", kind=EdgeKind.CALL, handoff=forward),
        Edge(source="b", target="a", kind=EdgeKind.CALL, handoff=back),
    ])
    assert _is_react_tool_loop(graph, ["a", "b"]) is dropped


def test_toolnode_react_loop_is_still_dropped(tmp_path):
    result = _scan(tmp_path, {"app.py": _TOOLS + """
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode

def agent(state):
    return llm.bind_tools([fetch_page, run_shell]).invoke(state["messages"])

g = StateGraph(dict)
g.add_node("agent", agent)
g.add_node("tools", ToolNode([fetch_page, run_shell]))
g.add_edge(START, "agent")
g.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": "__end__"})
g.add_edge("tools", "agent")
app = g.compile()
"""})
    assert _cycles(result) == []
    assert _rules(result, "confused-deputy")  # the path itself is still reported


def test_hand_written_executor_loop_is_still_dropped(tmp_path):
    result = _scan(tmp_path, {"app.py": _TOOLS + """
from langgraph.graph import START, StateGraph

def agent(state):
    return llm.bind_tools([fetch_page, run_shell]).invoke(state["messages"])

def execute(state):
    call = state["messages"][-1].tool_calls[0]
    return {"fetch_page": fetch_page, "run_shell": run_shell}[call["name"]].invoke(call["args"])

g = StateGraph(dict)
g.add_node("agent", agent)
g.add_node("action", execute)
g.add_edge(START, "agent")
g.add_edge("agent", "action")
g.add_edge("action", "agent")
app = g.compile()
"""})
    assert _cycles(result) == []


def test_handoff_flag_is_not_in_json_or_sarif(tmp_path):
    root = _write(tmp_path, {"app.py": _SWARM + """
alice = create_react_agent(m, [run_shell, create_handoff_tool(agent_name="bob")], name="alice")
bob = create_react_agent(m, [create_handoff_tool(agent_name="alice")], name="bob")
"""})
    result = scan_path(root)
    assert _cycles(result) == [["alice", "bob"]]

    def keys(value) -> set[str]:
        if isinstance(value, dict):
            return set(value) | {k for v in value.values() for k in keys(v)}
        if isinstance(value, list):
            return {k for v in value for k in keys(v)}
        return set()

    for rendered in (render_json(result), render_sarif(result)):
        assert "handoff" not in keys(json.loads(rendered))


# --------------------------------------------------------------------------- langgraph-supervisor

_WORKERS = _TOOLS + """
researcher = create_react_agent(m, [fetch_page], name="researcher")
coder = create_react_agent(m, [run_shell], name="coder")
"""

_SUPERVISOR_DETAIL = (
    "langgraph_supervisor.create_supervisor: supervisor routing to [researcher, coder] is not "
    "modeled"
)


def test_create_supervisor_is_an_unmodeled_framework_gap(tmp_path):
    root = _write(tmp_path, {"app.py": _WORKERS + """
from langgraph_supervisor import create_supervisor

app = create_supervisor([researcher, coder], model=m).compile()
"""})
    result = scan_path(root)
    gaps = _gaps(result, "unmodeled_framework")
    assert [g.detail for g in gaps] == [_SUPERVISOR_DETAIL]
    assert gaps[0].file.endswith("app.py")
    assert gaps[0].line == _line(root / "app.py", "create_supervisor([")
    # The workers are extracted as before.
    extraction = parse_langgraph_source(root / "app.py")
    assert {n.id for n in extraction.nodes} == {"researcher", "fetch_page", "coder", "run_shell"}
    assert {(e.source, e.target) for e in extraction.edges} == {
        ("researcher", "fetch_page"), ("coder", "run_shell")
    }
    assert {f.sink_id for f in _rules(result, "tool-injection")} == {"fetch_page", "run_shell"}


@pytest.mark.parametrize("imports,factory", [
    ("from langgraph_supervisor import create_supervisor as cs", "cs"),
    ("import langgraph_supervisor", "langgraph_supervisor.create_supervisor"),
    ("import langgraph_supervisor as lgs", "lgs.create_supervisor"),
    ("from langgraph_supervisor.supervisor import create_supervisor", "create_supervisor"),
    ("from langgraph_supervisor import supervisor", "supervisor.create_supervisor"),
    ("import langgraph_supervisor.supervisor", "langgraph_supervisor.supervisor.create_supervisor"),
])
def test_create_supervisor_imported_any_way(tmp_path, imports, factory):
    path = _write(tmp_path, {"app.py": _WORKERS + imports + f"""
app = {factory}([researcher, coder], model=m)
"""}) / "app.py"
    gaps = _gaps(parse_langgraph_source(path), "unmodeled_framework")
    assert [g.detail for g in gaps] == [_SUPERVISOR_DETAIL]


def test_create_supervisor_agents_keyword(tmp_path):
    path = _write(tmp_path, {"app.py": _WORKERS + """
from langgraph_supervisor import create_supervisor

workflow = create_supervisor(agents=[researcher, coder], model=m)
"""}) / "app.py"
    assert [g.detail for g in _gaps(parse_langgraph_source(path), "unmodeled_framework")] == [
        _SUPERVISOR_DETAIL
    ]


def test_create_supervisor_from_another_package_is_no_gap(tmp_path):
    path = _write(tmp_path, {"app.py": _WORKERS + """
from myproject.orchestration import create_supervisor

app = create_supervisor([researcher, coder], model=m)
"""}) / "app.py"
    assert _gaps(parse_langgraph_source(path), "unmodeled_framework") == []


def test_a_projects_own_create_supervisor_is_no_gap(tmp_path):
    path = _write(tmp_path, {"app.py": _WORKERS + """
import langgraph_swarm


def create_supervisor(agents, model):
    return agents


app = create_supervisor([researcher, coder], model=m)
"""}) / "app.py"
    assert _gaps(parse_langgraph_source(path), "unmodeled_framework") == []


def test_supervisor_handoff_tool_in_an_agents_tools_is_a_gap_not_a_tool(tmp_path):
    # Before: a shared TOOL node `create_handoff_tool`, classified FILE_WRITE (keyword `create`)
    # and AGENT_DELEGATION, with no gap.
    root = _write(tmp_path, {"app.py": _TOOLS + """
from langgraph_supervisor import create_handoff_tool

boss = create_react_agent(m, [word_count, create_handoff_tool(agent_name="coder")], name="boss")
"""})
    extraction = parse_langgraph_source(root / "app.py")
    assert "create_handoff_tool" not in {n.id for n in extraction.nodes}
    assert {(e.source, e.target) for e in extraction.edges} == {("boss", "word_count")}
    gaps = _gaps(extraction, "unmodeled_framework")
    assert [g.detail for g in gaps] == [
        "langgraph_supervisor.create_handoff_tool: create_handoff_tool(agent_name='coder') is not "
        "modeled"
    ]
    assert gaps[0].line == _line(root / "app.py", "boss = ")
    result = scan_path(root)
    assert not any("create_handoff_tool" in (f.path or f.nodes_involved) for f in result.findings)


def test_supervisor_forward_message_tool_is_a_gap(tmp_path):
    path = _write(tmp_path, {"app.py": _TOOLS + """
import langgraph_supervisor.handoff as h

boss = create_react_agent(m, [h.create_forward_message_tool("supervisor")], name="boss")
"""}) / "app.py"
    extraction = parse_langgraph_source(path)
    assert {n.id for n in extraction.nodes} == {"boss"}
    assert [g.detail for g in _gaps(extraction, "unmodeled_framework")] == [
        "langgraph_supervisor.create_forward_message_tool: "
        "h.create_forward_message_tool('supervisor') is not modeled"
    ]


def test_supervisor_tools_inside_create_supervisor_are_one_gap(tmp_path):
    path = _write(tmp_path, {"app.py": _WORKERS + """
from langgraph_supervisor import create_handoff_tool, create_supervisor

app = create_supervisor(
    [researcher, coder],
    model=m,
    tools=[create_handoff_tool(agent_name="coder", name="assign_to_coder")],
)
"""}) / "app.py"
    assert [g.detail for g in _gaps(parse_langgraph_source(path), "unmodeled_framework")] == [
        _SUPERVISOR_DETAIL
    ]


def test_swarm_and_supervisor_handoffs_in_one_file(tmp_path):
    path = _write(tmp_path, {"app.py": _TOOLS + """
from langgraph_supervisor import create_handoff_tool as sup_handoff
from langgraph_swarm import create_handoff_tool

alice = create_react_agent(m, [run_shell, create_handoff_tool(agent_name="bob")], name="alice")
bob = create_react_agent(m, [sup_handoff(agent_name="alice")], name="bob")
"""}) / "app.py"
    extraction = parse_langgraph_source(path)
    assert {(e.source, e.target) for e in extraction.edges if e.handoff} == {("alice", "bob")}
    assert {n.id for n in extraction.nodes} == {"alice", "run_shell", "bob"}
    assert len(_gaps(extraction, "unmodeled_framework")) == 1


# --------------------------------------------------------------------------- list path_map

_ROUTED = """
import subprocess

import requests
from langgraph.graph import END, START, StateGraph

def fetch(state):
    return {"cmd": requests.get(state["url"]).text}

def shell(state):
    subprocess.run(state["cmd"], shell=True)
    return state

def done(state):
    return state

builder = StateGraph(dict)
builder.add_node("fetch", fetch)
builder.add_node("shell", shell)
builder.add_node("done", done)
builder.add_edge(START, "fetch")
builder.add_edge("shell", END)
builder.add_edge("done", END)
"""


@pytest.mark.parametrize("call", [
    'builder.add_conditional_edges("fetch", route, ["shell", "done"])',
    'builder.add_conditional_edges("fetch", route, ("shell", "done"))',
    'builder.add_conditional_edges("fetch", route, path_map=["shell", "done", END])',
])
def test_list_path_map_is_read_as_edges(tmp_path, call):
    root = _write(tmp_path, {"app.py": _ROUTED + call + "\napp = builder.compile()\n"})
    extraction = parse_langgraph_source(root / "app.py")
    assert {("fetch", "shell"), ("fetch", "done")} <= _calls(extraction)
    assert [u.kind for u in extraction.unresolved] == []
    result = scan_path(root)
    assert [f.path for f in _rules(result, "confused-deputy")] == [["fetch", "shell"]]


def test_list_path_map_end_constant(tmp_path):
    path = _write(tmp_path, {"app.py": _ROUTED +
                             'builder.add_conditional_edges("fetch", route, ["shell", END])\n'})
    assert ("fetch", "__end__") in _calls(parse_langgraph_source(path / "app.py"))


@pytest.mark.parametrize("element", ["pick()", "*OTHERS", "NAMES[0]"])
def test_list_path_map_with_a_computed_element(tmp_path, element):
    call = f'builder.add_conditional_edges("fetch", route, ["shell", {element}])\n'
    root = _write(tmp_path, {"app.py": _ROUTED + call})
    extraction = parse_langgraph_source(root / "app.py")
    assert ("fetch", "shell") in _calls(extraction)
    assert ("fetch", "done") not in _calls(extraction)
    gaps = [u for u in extraction.unresolved if u.kind.startswith("dynamic_conditional")]
    assert [g.kind for g in gaps] == ["dynamic_conditional_target"]
    assert gaps[0].line == _line(root / "app.py", "add_conditional_edges")


def test_path_map_in_a_variable_is_still_a_gap(tmp_path):
    path = _write(tmp_path, {"app.py": _ROUTED + """
TARGETS = ["shell", "done"]
builder.add_conditional_edges("fetch", route, TARGETS)
"""}) / "app.py"
    extraction = parse_langgraph_source(path)
    assert [u.kind for u in extraction.unresolved] == ["dynamic_conditional_edges"]
    assert not any(e.source == "fetch" for e in extraction.edges)
