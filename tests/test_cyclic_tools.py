"""D38: cyclic delegation through agents that have tools.

Agents with tools take part in cycle detection; only a two-node LangGraph loop in which a node runs
tools (the ReAct `agent <-> tools` shape) is dropped. Every loop below reaches a dangerous sink, so
a missing finding can only come from the ReAct filter or the boundary exclusion, never from the
"no reachable sink" rule.
"""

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


def _agent(node_id, origin="langgraph", **kw):
    return Node(id=node_id, kind=NodeKind.AGENT, name=node_id,
                provenance=Provenance(origin=origin), **kw)


def _shell_tool(node_id="run_shell", origin="langgraph"):
    return Node(id=node_id, kind=NodeKind.TOOL, name=node_id, provenance=Provenance(origin=origin),
                detected_calls=[CallEvidence(qualified_name="subprocess.run")])


def _cycles(nodes, edges):
    graph = build_graph(ExtractionResult(nodes=nodes, edges=edges))
    boundaries = detect_boundaries(graph, Config())
    findings = run_rules(graph, enumerate_taint_paths(graph, boundaries), boundaries)
    return [f for f in findings if f.rule_id == "cyclic-delegation"]


def _call(a, b):
    return Edge(source=a, target=b, kind=EdgeKind.CALL)


def _delegate(a, b):
    return Edge(source=a, target=b, kind=EdgeKind.DELEGATION)


def test_langgraph_react_loop_reaching_a_sink_is_not_reported():
    # assistant <-> tools, the executor running a shell tool: a ReAct loop, not delegation.
    nodes = [_agent("assistant"), _agent("tools"), _shell_tool()]
    edges = [_call("assistant", "tools"), _call("tools", "assistant"),
             _delegate("tools", "run_shell")]
    assert _cycles(nodes, edges) == []


def test_langgraph_react_loop_with_tools_bound_on_both_sides_is_not_reported():
    # The model node has the tools bound (`bind_tools`) and the executor runs them.
    nodes = [_agent("agent"), _agent("tools"), _shell_tool()]
    edges = [_call("agent", "tools"), _call("tools", "agent"),
             _delegate("agent", "run_shell"), _delegate("tools", "run_shell")]
    assert _cycles(nodes, edges) == []


def test_langgraph_two_node_loop_without_tools_is_reported():
    # No node delegates to a TOOL: not the ReAct shape, so the two-node loop is delegation.
    nodes = [_agent("supervisor"), _agent("worker"),
             _agent("danger", detected_calls=[CallEvidence(qualified_name="subprocess.run")])]
    edges = [_call("supervisor", "worker"), _call("worker", "supervisor"),
             _call("worker", "danger")]
    found = _cycles(nodes, edges)
    assert [set(f.nodes_involved) for f in found] == [{"supervisor", "worker"}]


def test_agent_sdk_handoff_loop_between_agents_with_tools_is_reported():
    # OpenAI Agents triage <-> specialist, both with tools: 1.6.0 dropped both agents.
    o = "openai_agents"
    nodes = [_agent("triage", origin=o), _agent("seat_agent", origin=o),
             Node(id="lookup", kind=NodeKind.TOOL, name="lookup", provenance=Provenance(origin=o)),
             _shell_tool(origin=o)]
    edges = [_call("triage", "seat_agent"), _call("seat_agent", "triage"),
             _delegate("triage", "lookup"), _delegate("seat_agent", "run_shell")]
    found = _cycles(nodes, edges)
    assert [set(f.nodes_involved) for f in found] == [{"triage", "seat_agent"}]


def test_mixed_origin_two_node_loop_with_tools_is_reported():
    # A LangGraph node and an imported SDK agent: only an all-LangGraph pair is a ReAct loop.
    nodes = [_agent("router"), _agent("helper", origin="openai_agents"),
             _shell_tool(origin="openai_agents")]
    edges = [_call("router", "helper"), _call("helper", "router"), _delegate("helper", "run_shell")]
    found = _cycles(nodes, edges)
    assert [set(f.nodes_involved) for f in found] == [{"router", "helper"}]


def test_langgraph_supervisor_with_two_tool_using_workers_is_reported():
    # supervisor -> researcher / coder (create_react_agent nodes with tools) -> supervisor.
    nodes = [_agent("supervisor"), _agent("researcher"), _agent("coder"),
             Node(id="web_search", kind=NodeKind.TOOL, name="web_search",
                  provenance=Provenance(origin="langgraph")),
             _shell_tool()]
    edges = [_call("supervisor", "researcher"), _call("supervisor", "coder"),
             _call("researcher", "supervisor"), _call("coder", "supervisor"),
             _delegate("researcher", "web_search"), _delegate("coder", "run_shell")]
    found = _cycles(nodes, edges)
    assert [set(f.nodes_involved) for f in found] == [{"supervisor", "researcher", "coder"}]


def test_langgraph_peers_with_different_tools_are_reported():
    # researcher (fetch_page) <-> coder (run_shell): two agents handing off, not model + executor.
    nodes = [_agent("researcher"), _agent("coder"),
             Node(id="fetch_page", kind=NodeKind.TOOL, name="fetch_page",
                  provenance=Provenance(origin="langgraph")),
             _shell_tool()]
    edges = [_call("researcher", "coder"), _call("coder", "researcher"),
             _delegate("researcher", "fetch_page"), _delegate("coder", "run_shell")]
    found = _cycles(nodes, edges)
    assert [set(f.nodes_involved) for f in found] == [{"researcher", "coder"}]


def test_langgraph_supervisor_with_one_tool_using_worker_is_missed():
    # D38's known trade: this has the ReAct shape, so it is dropped. Pinned so a change is seen.
    nodes = [_agent("supervisor"), _agent("coder"), _shell_tool()]
    edges = [_call("supervisor", "coder"), _call("coder", "supervisor"),
             _delegate("coder", "run_shell")]
    assert _cycles(nodes, edges) == []


def test_trust_boundary_node_still_breaks_a_handoff_loop():
    # A human-approval node is left out of cycle detection, as before D38.
    o = "openai_agents"
    nodes = [_agent("triage", origin=o), _agent("approver", origin=o, is_interrupt_point=True),
             _shell_tool(origin=o)]
    edges = [_call("triage", "approver"), _call("approver", "triage"),
             _delegate("triage", "run_shell")]
    assert _cycles(nodes, edges) == []
