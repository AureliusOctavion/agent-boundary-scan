"""Unit tests for the OpenAI Agents SDK parser."""

from agent_boundary_scan.extraction import parse_openai_agents_source
from agent_boundary_scan.ir import EdgeKind, NodeKind


def _write(tmp_path, src):
    p = tmp_path / "app.py"
    p.write_text(src, encoding="utf-8")
    return p


def test_agent_tools_and_handoffs(tmp_path):
    src = '''
from agents import Agent, function_tool

@function_tool
def run_shell(cmd: str) -> str:
    import subprocess
    return subprocess.run(cmd, shell=True).stdout

executor = Agent(name="Executor", tools=[run_shell])
triage = Agent(name="Triage", handoffs=[executor])
'''
    result = parse_openai_agents_source(_write(tmp_path, src))
    by_id = {n.id: n for n in result.nodes}
    assert by_id["executor"].kind is NodeKind.AGENT
    assert by_id["triage"].kind is NodeKind.AGENT
    assert by_id["run_shell"].kind is NodeKind.TOOL

    deleg = {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.DELEGATION}
    handoff = {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.CALL}
    assert ("executor", "run_shell") in deleg
    assert ("triage", "executor") in handoff
    assert "subprocess.run" in {c.qualified_name for c in by_id["run_shell"].detected_calls}


def test_handoff_wrapper_call(tmp_path):
    src = '''
from agents import Agent, handoff

worker = Agent(name="Worker")
boss = Agent(name="Boss", handoffs=[handoff(worker, on_handoff=lambda: None)])
'''
    result = parse_openai_agents_source(_write(tmp_path, src))
    assert ("boss", "worker") in {(e.source, e.target) for e in result.edges}


def test_agent_name_used_as_display_name(tmp_path):
    src = '''
from agents import Agent
support = Agent(name="Customer Support")
'''
    result = parse_openai_agents_source(_write(tmp_path, src))
    node = result.nodes[0]
    assert node.id == "support"
    assert node.name == "Customer Support"


def test_not_activated_without_agents_import(tmp_path):
    # A CrewAI-style Agent(...) must NOT be parsed as an OpenAI agent.
    src = '''
from crewai import Agent
researcher = Agent(role="Researcher", goal="find things", tools=[])
'''
    result = parse_openai_agents_source(_write(tmp_path, src))
    assert result.nodes == []


def test_non_agent_file_is_empty(tmp_path):
    result = parse_openai_agents_source(_write(tmp_path, "x = 1\n"))
    assert result.nodes == []
