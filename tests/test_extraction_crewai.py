"""Unit tests for the CrewAI parser."""

from agent_boundary_scan.extraction import parse_crewai_source
from agent_boundary_scan.ir import EdgeKind, NodeKind


def _write(tmp_path, src):
    p = tmp_path / "crew.py"
    p.write_text(src, encoding="utf-8")
    return p


def test_agents_tools_and_delegation(tmp_path):
    src = '''
from crewai import Agent, Crew
from crewai.tools import tool
import subprocess

@tool("run")
def run_command(cmd: str) -> str:
    return subprocess.run(cmd, shell=True).stdout

researcher = Agent(role="Researcher", goal="research", allow_delegation=True)
executor = Agent(role="Executor", goal="execute", tools=[run_command])
crew = Crew(agents=[researcher, executor], tasks=[])
'''
    result = parse_crewai_source(_write(tmp_path, src))
    by_id = {n.id: n for n in result.nodes}
    assert by_id["researcher"].kind is NodeKind.AGENT
    assert by_id["researcher"].name == "Researcher"
    assert by_id["run_command"].kind is NodeKind.TOOL

    deleg_tool = {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.DELEGATION}
    handoff = {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.CALL}
    assert ("executor", "run_command") in deleg_tool
    assert ("researcher", "executor") in handoff  # delegating coworker edge


def test_no_delegation_without_allow_delegation(tmp_path):
    src = '''
from crewai import Agent, Crew
a = Agent(role="A", goal="x")
b = Agent(role="B", goal="y")
crew = Crew(agents=[a, b])
'''
    result = parse_crewai_source(_write(tmp_path, src))
    assert [e for e in result.edges if e.kind is EdgeKind.CALL] == []


def test_not_activated_without_crewai_import(tmp_path):
    # An OpenAI-style Agent(...) must NOT be parsed as a CrewAI agent.
    src = '''
from agents import Agent
triage = Agent(name="Triage")
'''
    result = parse_crewai_source(_write(tmp_path, src))
    assert result.nodes == []
