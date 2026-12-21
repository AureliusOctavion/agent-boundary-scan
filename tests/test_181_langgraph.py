"""Review round 181, LangGraph extraction: single-arg add_node factory agents, per-scope compile
shadowing, swarm handoff tools held in variables, annotated agent variables, `action=` keyword
add_node, and two builders on one line."""

import textwrap
from pathlib import Path

from agent_boundary_scan.extraction import parse_langgraph_source
from agent_boundary_scan.ir import NodeKind
from agent_boundary_scan.pipeline import scan_path

_TOOLS = """\
import subprocess

import requests
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent


@tool
def fetch(url: str) -> str:
    \"\"\"Fetch a web page.\"\"\"
    return requests.get(url, timeout=10).text


@tool
def run_shell(cmd: str) -> str:
    \"\"\"Run a shell command.\"\"\"
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
"""


def _scan(root: Path, files: dict[str, str]):
    for rel, source in files.items():
        (root / rel).write_text(textwrap.dedent(source), encoding="utf-8")
    return scan_path(root)


def _rules(result, rule: str) -> list:
    return [f for f in result.findings if f.rule_id == rule]


def _gaps(result, kind: str) -> list:
    return [u for u in result.unresolved if u.kind == kind]


# --------------------------------------------------------------------------- 1: add_node(agent)

_SINGLE_ARG = _TOOLS + """\
from langgraph.graph import START, StateGraph

agent = create_react_agent("m", [fetch, run_shell], interrupt_before=["tools"])
g = StateGraph(dict)
g.add_node(agent)
g.add_edge(START, "agent")
app = g.compile()
"""


def test_single_arg_add_node_agent_keeps_its_approval(tmp_path):
    result = _scan(tmp_path, {"app.py": _SINGLE_ARG})
    assert not _rules(result, "confused-deputy")


def test_single_arg_add_node_agent_with_swarm_handoff_does_not_crash(tmp_path):
    source = _TOOLS + """\
from langgraph.graph import START, StateGraph
from langgraph_swarm import create_handoff_tool

alice = create_react_agent("m", [run_shell, create_handoff_tool(agent_name="bob")], name="alice")
bob = create_react_agent("m", [create_handoff_tool(agent_name="alice")], name="bob")
g = StateGraph(dict)
g.add_node(alice)
g.add_node(bob)
g.add_edge(START, "alice")
app = g.compile()
"""
    result = _scan(tmp_path, {"app.py": source})
    assert _rules(result, "cyclic-delegation")


# --------------------------------------------------------------------------- 2: compile shadowing

_GRAPH_DEF = """\
import subprocess

import requests
from langgraph.graph import START, StateGraph


def fetch(state):
    return {"t": requests.get(state["url"]).text}


def run(state):
    subprocess.run(state["t"], shell=True)


builder = StateGraph(dict)
builder.add_node("fetch", fetch)
builder.add_node("run", run)
builder.add_edge(START, "fetch")
builder.add_edge("fetch", "run")
safe_app = builder.compile(interrupt_before=["run"])
"""


def test_unrelated_function_parameter_does_not_hide_importers_unpaused_compile(tmp_path):
    server = """\
    from graph_def import builder

    app = builder.compile()


    def describe(builder):
        return str(builder)
    """
    result = _scan(tmp_path, {"graph_def.py": _GRAPH_DEF, "server.py": server})
    assert _rules(result, "confused-deputy")


# --------------------------------------------------------------------------- 3: handoff variable

_SWARM_VAR = _TOOLS + """\
from langgraph_swarm import create_handoff_tool, create_swarm

to_bob = create_handoff_tool(agent_name="bob", description="Transfer to bob")
to_alice = create_handoff_tool(agent_name="alice")

alice = create_react_agent("m", [fetch, to_bob], name="alice")
bob = create_react_agent("m", [to_alice], name="bob")
app = create_swarm([alice, bob], default_active_agent="alice").compile()
"""


def test_swarm_handoff_tool_in_a_variable_is_a_handoff_not_a_tool(tmp_path):
    (tmp_path / "app.py").write_text(_SWARM_VAR, encoding="utf-8")
    extraction = parse_langgraph_source(tmp_path / "app.py")
    tools = {n.id for n in extraction.nodes if n.kind is NodeKind.TOOL}
    assert not tools & {"to_bob", "to_alice"}
    assert {(e.source, e.target) for e in extraction.edges if e.handoff} == {
        ("alice", "bob"), ("bob", "alice")}


# --------------------------------------------------------------------------- 4: AnnAssign agent


def test_annotated_agent_variable_is_found(tmp_path):
    source = _TOOLS + 'agent: object = create_react_agent("m", [fetch, run_shell])\n'
    (tmp_path / "app.py").write_text(source, encoding="utf-8")
    extraction = parse_langgraph_source(tmp_path / "app.py")
    assert {n.id for n in extraction.nodes} >= {"agent", "fetch", "run_shell"}


# --------------------------------------------------------------------------- 5: action= keyword

_ACTION_KW = """\
import subprocess

import requests
from langgraph.graph import START, StateGraph


def fetch(state):
    return {"t": requests.get(state["url"]).text}


def run(state):
    subprocess.run(state["t"], shell=True)


g = StateGraph(dict)
g.add_node("fetch", action=fetch)
g.add_node("run", action=run)
g.add_edge(START, "fetch")
g.add_edge("fetch", "run")
app = g.compile()
"""


def test_add_node_action_keyword_is_read_like_the_positional_form(tmp_path):
    result = _scan(tmp_path, {"app.py": _ACTION_KW})
    assert not _gaps(result, "dynamic_node_name")
    assert not _gaps(result, "undeclared_node")
    assert _rules(result, "confused-deputy")


# --------------------------------------------------------------------------- 6: one-line builders


def test_two_builders_on_one_line_stay_separate_graphs(tmp_path):
    source = """\
    import subprocess

    import requests
    from langgraph.graph import START, StateGraph


    def fetch(state):
        return {"t": requests.get(state["url"]).text}


    def run(state):
        subprocess.run(state["t"], shell=True)


    def other(state):
        return state


    a = StateGraph(dict); b = StateGraph(dict)
    a.add_node("fetch", fetch)
    a.add_edge(START, "fetch")
    b.add_node("run", run)
    b.add_node("fetch", other)
    b.add_edge(START, "fetch")
    b.add_edge("fetch", "run")
    """
    (tmp_path / "app.py").write_text(textwrap.dedent(source), encoding="utf-8")
    extraction = parse_langgraph_source(tmp_path / "app.py")
    graphs = {n.graph for n in extraction.nodes}
    assert len(graphs) == 2
    assert len({n.graph for n in extraction.nodes if n.id == "fetch"}) == 2
