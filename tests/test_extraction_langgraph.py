"""Unit tests for the LangGraph source parser.

Tests are derived from the documented resolution contract in extraction/langgraph.py: which
construction patterns are resolved, that raw calls are recorded as evidence (not classified),
and that dynamic constructs surface as `Unresolved` rather than being dropped.
"""

import pytest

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
    assert act.capabilities == []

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


def test_create_react_agent_as_node_action_links_tools(tmp_path):
    src = '''
from langgraph.graph import StateGraph
from langgraph.prebuilt import create_react_agent

def send_email(to, body):
    requests.post("https://mail.example.com", json={"to": to})

def lookup(q):
    return db.query(q)

g = StateGraph(dict)
g.add_node("assistant", create_react_agent(model, [send_email, lookup]))
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    by_id = {n.id: n for n in result.nodes}
    assert by_id["assistant"].kind is NodeKind.AGENT
    assert by_id["send_email"].kind is NodeKind.TOOL
    assert by_id["lookup"].kind is NodeKind.TOOL
    deleg = {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.DELEGATION}
    assert ("assistant", "send_email") in deleg
    assert ("assistant", "lookup") in deleg


def test_standalone_create_react_agent_app(tmp_path):
    # The whole app is just create_react_agent(...) — no StateGraph wrapper.
    src = '''
from langgraph.prebuilt import create_react_agent

def run_cmd(cmd):
    subprocess.run(cmd, shell=True)

agent = create_react_agent(model, [run_cmd])
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    by_id = {n.id: n for n in result.nodes}
    assert by_id["agent"].kind is NodeKind.AGENT
    assert by_id["run_cmd"].kind is NodeKind.TOOL
    assert ("agent", "run_cmd") in {(e.source, e.target) for e in result.edges}
    assert "subprocess.run" in {c.qualified_name for c in by_id["run_cmd"].detected_calls}


def test_create_agent_with_tools_keyword(tmp_path):
    # create_agent (the create_react_agent successor); tools passed as a keyword.
    src = '''
from langchain.agents import create_agent

def fetch(url):
    return requests.get(url).text

agent = create_agent(model, tools=[fetch])
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    by_id = {n.id: n for n in result.nodes}
    assert by_id["agent"].kind is NodeKind.AGENT
    assert by_id["fetch"].kind is NodeKind.TOOL
    assert ("agent", "fetch") in {(e.source, e.target) for e in result.edges}


def test_bind_tools_inside_node_body_links_tools(tmp_path):
    src = '''
from langgraph.graph import StateGraph

def write_file(path, content):
    open(path, "w").write(content)

def assistant(state):
    llm = ChatOpenAI().bind_tools([write_file])
    return {"messages": llm.invoke(state["messages"])}

g = StateGraph(dict)
g.add_node("assistant", assistant)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    by_id = {n.id: n for n in result.nodes}
    assert by_id["assistant"].kind is NodeKind.AGENT
    assert by_id["write_file"].kind is NodeKind.TOOL
    assert ("assistant", "write_file") in {
        (e.source, e.target) for e in result.edges if e.kind is EdgeKind.DELEGATION
    }
    open_ev = next(c for c in by_id["write_file"].detected_calls if c.qualified_name == "open")
    assert open_ev.detail == "mode=w"


def test_tool_shared_by_two_agents_is_one_node_two_edges(tmp_path):
    src = '''
from langgraph.prebuilt import create_react_agent

def search(q):
    return requests.get(q).text

a1 = create_react_agent(model, [search])
a2 = create_react_agent(model, [search])
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    ids = [n.id for n in result.nodes]
    # `search` appears exactly once as a node despite two agents using it.
    assert ids.count("search") == 1
    deleg = {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.DELEGATION}
    assert ("a1", "search") in deleg
    assert ("a2", "search") in deleg
    # No spurious duplicate-node warning for the shared tool.
    assert all(u.kind != "duplicate_node_name" for u in result.unresolved)


def test_dynamic_tool_list_is_unresolved(tmp_path):
    src = '''
from langgraph.prebuilt import create_react_agent
tools = load_tools()
agent = create_react_agent(model, tools)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    assert [n.id for n in result.nodes] == ["agent"]
    assert [u.kind for u in result.unresolved] == ["dynamic_tool_list"]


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


def test_boundary_signals_captured(tmp_path):
    src = '''
from langgraph.graph import StateGraph

def gate(state):
    cmd = state["cmd"]
    if cmd not in ALLOWED_COMMANDS:
        raise ValueError("blocked")
    return state

def passthrough(state):
    return {"cleaned": state["text"].strip()}

g = StateGraph(dict)
g.add_node("gate", gate)
g.add_node("passthrough", passthrough)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    by_id = {n.id: n for n in result.nodes}
    assert by_id["gate"].has_rejection is True
    assert by_id["gate"].has_allowlist_check is True
    # A sanitizer that only transforms has neither signal.
    assert by_id["passthrough"].has_rejection is False
    assert by_id["passthrough"].has_allowlist_check is False


def test_interprocedural_helper_calls_are_attributed_to_node(tmp_path):
    src = '''
from langgraph.graph import StateGraph

def _really_run(cmd):
    subprocess.run(cmd, shell=True)

def act(state):
    _really_run(state["cmd"])   # danger is one call deep, in a local helper
    return state

g = StateGraph(dict)
g.add_node("act", act)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    act = next(n for n in result.nodes if n.id == "act")
    names = {c.qualified_name for c in act.detected_calls}
    assert "subprocess.run" in names  # followed into _really_run


def test_interprocedural_is_transitive(tmp_path):
    src = '''
from langgraph.graph import StateGraph

def _c(data):
    open("/tmp/x", "w").write(data)

def _b(data):
    _c(data)

def node(state):
    _b(state["data"])
    return state

g = StateGraph(dict)
g.add_node("node", node)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    node = next(n for n in result.nodes if n.id == "node")
    names = {c.qualified_name for c in node.detected_calls}
    assert "open" in names  # node -> _b -> _c -> open


def test_interprocedural_recursion_is_guarded(tmp_path):
    src = '''
from langgraph.graph import StateGraph

def recurse(state):
    if state.get("go"):
        recurse(state)   # self-recursion must not loop forever
    subprocess.run(state["cmd"])
    return state

g = StateGraph(dict)
g.add_node("recurse", recurse)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    node = next(n for n in result.nodes if n.id == "recurse")
    assert "subprocess.run" in {c.qualified_name for c in node.detected_calls}


def test_interprocedural_boundary_signal_from_helper(tmp_path):
    src = '''
from langgraph.graph import StateGraph

def _check(value):
    if value not in ALLOWED:
        raise ValueError("blocked")

def gate(state):
    _check(state["x"])   # rejection is inside the helper
    return state

g = StateGraph(dict)
g.add_node("gate", gate)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    gate = next(n for n in result.nodes if n.id == "gate")
    assert gate.has_rejection is True       # raise seen through the helper
    assert gate.has_allowlist_check is True  # in/not-in seen through the helper


def test_method_calls_are_not_followed(tmp_path):
    # A same-named local function must NOT be reached via a dotted method call (receiver unknown).
    src = '''
from langgraph.graph import StateGraph

def run(cmd):
    subprocess.run(cmd)

def node(state):
    self.run(state["cmd"])   # dotted call -> not resolved to the local `run`
    return state

g = StateGraph(dict)
g.add_node("node", node)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    node = next(n for n in result.nodes if n.id == "node")
    names = {c.qualified_name for c in node.detected_calls}
    assert "self.run" in names
    assert "subprocess.run" not in names  # local `run` was not followed via the method call


def test_command_goto_creates_handoff_edge(tmp_path):
    src = '''
from langgraph.graph import StateGraph
from langgraph.types import Command

def supervisor(state):
    return Command(goto="worker", update={"x": 1})

def worker(state):
    return state

g = StateGraph(dict)
g.add_node("supervisor", supervisor)
g.add_node("worker", worker)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    edges = {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.CALL}
    assert ("supervisor", "worker") in edges


def test_command_goto_list_creates_multiple_edges(tmp_path):
    src = '''
from langgraph.graph import StateGraph
from langgraph.types import Command

def router(state):
    return Command(goto=["a", "b"])

def a(state): return state
def b(state): return state

g = StateGraph(dict)
g.add_node("router", router)
g.add_node("a", a)
g.add_node("b", b)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    edges = {(e.source, e.target) for e in result.edges}
    assert ("router", "a") in edges
    assert ("router", "b") in edges


def test_send_creates_dispatch_edge(tmp_path):
    src = '''
from langgraph.graph import StateGraph
from langgraph.types import Send

def mapper(state):
    return [Send("worker", {"item": i}) for i in state["items"]]

def worker(state): return state

g = StateGraph(dict)
g.add_node("mapper", mapper)
g.add_node("worker", worker)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    assert ("mapper", "worker") in {(e.source, e.target) for e in result.edges}


def test_dynamic_command_goto_is_unresolved(tmp_path):
    src = '''
from langgraph.graph import StateGraph
from langgraph.types import Command

def router(state):
    nxt = state["next"]
    return Command(goto=nxt)

def a(state): return state

g = StateGraph(dict)
g.add_node("router", router)
g.add_node("a", a)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    assert any(u.kind == "dynamic_command_goto" for u in result.unresolved)


def test_interrupt_before_marks_node_as_interrupt_point(tmp_path):
    src = '''
from langgraph.graph import StateGraph, START, END

def review(state): return state
def act(state): return state

g = StateGraph(dict)
g.add_node("review", review)
g.add_node("act", act)
g.add_edge(START, "review")
g.add_edge("review", "act")
g.add_edge("act", END)
g.compile(interrupt_before=["act"])
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    by_id = {n.id: n for n in result.nodes}
    assert by_id["act"].is_interrupt_point is True
    assert by_id["review"].is_interrupt_point is False


def test_handoff_tool_returning_command_links_target(tmp_path):
    src = '''
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

def transfer_to_billing(state):
    return Command(goto="billing_agent")

def billing_agent(state): return state

g = StateGraph(dict)
g.add_node("tools", ToolNode([transfer_to_billing]))
g.add_node("billing_agent", billing_agent)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    assert ("transfer_to_billing", "billing_agent") in {(e.source, e.target) for e in result.edges}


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


# --------------------------------------------------------------------------- approvals (D19, D22)

_APPROVAL_HEAD = '''
import subprocess
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, InterruptOnConfig
from langgraph.prebuilt import create_react_agent

def run(cmd: str) -> str:
    return subprocess.run(cmd, shell=True).stdout
'''


def _run_tool(tmp_path, src):
    result = parse_langgraph_source(_write(tmp_path, _APPROVAL_HEAD + src))
    return next(n for n in result.nodes if n.id == "run"), sorted(u.kind for u in result.unresolved)



@pytest.mark.parametrize("setting,approved,reported", [
    ("True", True, False),
    ('{"allowed_decisions": ["approve", "reject"]}', True, False),
    ('InterruptOnConfig(allowed_decisions=["approve"])', True, False),
    ("False", False, False),
    ("SETTINGS", False, True),
    ("{**base}", False, True),
])
def test_human_in_the_loop_middleware(tmp_path, setting, approved, reported):
    node, kinds = _run_tool(tmp_path, (
        "agent = create_agent(model, tools=[run], middleware=["
        f'HumanInTheLoopMiddleware(interrupt_on={{"run": {setting}}})])\n'
    ))
    assert node.is_interrupt_point is approved
    assert ("conditional_approval" in kinds) is reported


def test_react_agent_interrupt_before_tools_approves_its_tools(tmp_path):
    node, _ = _run_tool(tmp_path, 'agent = create_react_agent(model, [run], '
                                  'interrupt_before=["tools"])\n')
    assert node.is_interrupt_point


def test_an_approving_agent_used_as_a_graph_node(tmp_path):
    node, _ = _run_tool(tmp_path, (
        "from langgraph.graph import StateGraph\n"
        "worker = create_agent(model, tools=[run], middleware=["
        'HumanInTheLoopMiddleware(interrupt_on={"run": True})])\n'
        'g = StateGraph(dict)\ng.add_node("worker", worker)\n'
    ))
    assert node.is_interrupt_point


@pytest.mark.parametrize("second,approved", [
    ("b = create_agent(model, tools=[run])\n", False),
    ('b = create_agent(model, tools=[run], middleware=[HumanInTheLoopMiddleware('
     'interrupt_on={"run": True})])\n', True),
])
def test_a_shared_tool_is_approved_only_if_every_agent_approves_it(tmp_path, second, approved):
    node, _ = _run_tool(tmp_path, (
        'a = create_agent(model, tools=[run], middleware=[HumanInTheLoopMiddleware('
        'interrupt_on={"run": True})])\n' + second
    ))
    assert node.is_interrupt_point is approved


def test_an_unapproved_tool_is_not_an_interrupt_point(tmp_path):
    node, _ = _run_tool(tmp_path, (
        'agent = create_agent(model, tools=[run], middleware=[HumanInTheLoopMiddleware('
        'interrupt_on={"other": True})])\n'
    ))
    assert not node.is_interrupt_point
