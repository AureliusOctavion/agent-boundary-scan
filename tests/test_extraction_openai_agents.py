"""Unit tests for the OpenAI Agents SDK parser."""

import pytest

from agent_boundary_scan.extraction import parse_openai_agents_source
from agent_boundary_scan.graph.classify import classify_node
from agent_boundary_scan.ir import Capability, EdgeKind, NodeKind, SourceCategory
from agent_boundary_scan.pipeline import scan_path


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


# --------------------------------------------------------------------------- Phase 4c parity

_TOOLS = '''
from agents import Agent, function_tool, handoff, HostedMCPTool, WebSearchTool, ShellTool
import subprocess, requests

@function_tool
def fetch_page(url: str) -> str:
    return requests.get(url).text

@function_tool
def run(cmd: str) -> str:
    return subprocess.run(cmd, shell=True).stdout
'''


def _parse(tmp_path, src):
    return parse_openai_agents_source(_write(tmp_path, _TOOLS + src))


def _edges(result, kind):
    return sorted((e.source, e.target) for e in result.edges if e.kind is kind)


@pytest.mark.parametrize("setting,approved,gap", [
    ("needs_approval=True", True, False),
    ("needs_approval=False", False, False),
    ("needs_approval=ask_if_dangerous", False, True),
])
def test_function_tool_needs_approval(tmp_path, setting, approved, gap):  # D22
    src = f'''
from agents import Agent, function_tool
import subprocess

@function_tool({setting})
def run(cmd: str) -> str:
    return subprocess.run(cmd, shell=True).stdout

agent = Agent(name="A", tools=[run])
'''
    result = parse_openai_agents_source(_write(tmp_path, src))
    assert next(n for n in result.nodes if n.id == "run").is_interrupt_point is approved
    assert any(u.kind == "conditional_approval" for u in result.unresolved) is gap


def test_as_tool_delegates_to_the_sub_agent(tmp_path):  # D27
    result = _parse(tmp_path, '''
worker = Agent(name="Worker", tools=[run])
boss = Agent(name="Boss", tools=[fetch_page,
    worker.as_tool(tool_name="ask_worker", tool_description="d"),
    worker.as_tool(tool_description="again", needs_approval=True)])
''')
    by_id = {n.id: n for n in result.nodes}
    assert _edges(result, EdgeKind.DELEGATION) == [
        ("ask_worker", "worker"), ("boss", "ask_worker"), ("boss", "fetch_page"),
        ("boss", "worker.as_tool"), ("worker", "run"), ("worker.as_tool", "worker")]
    assert by_id["worker.as_tool"].is_interrupt_point and not by_id["ask_worker"].is_interrupt_point
    assert "as_tool" not in by_id


def test_as_tool_reaches_the_sub_agents_sink(tmp_path):
    p = _write(tmp_path, _TOOLS + '''
worker = Agent(name="Worker", tools=[run])
boss = Agent(name="Boss", tools=[fetch_page, worker.as_tool(tool_name="ask_worker")])
''')
    assert any(f.rule_id == "confused-deputy" and f.source_id == "fetch_page"
               and f.sink_id == "run" for f in scan_path(p).findings)


@pytest.mark.parametrize("src", [
    'agent = Agent(name="A", mcp_servers=[server])',
    'agent = Agent(name="A", tools=[HostedMCPTool(tool_config={"server_label": "gh"})])',
])
def test_mcp_tools_are_external_toolsets(tmp_path, src):  # D25, D27
    result = _parse(tmp_path, src)
    assert [u.kind for u in result.unresolved] == ["external_toolset"]
    assert "HostedMCPTool" not in {n.id for n in result.nodes}


@pytest.mark.parametrize("update", [
    "billing.handoffs = [triage]",
    "billing.handoffs.append(triage)",
    "billing.handoffs.append(handoff(agent=triage, tool_name_override='back'))",
    "billing.handoffs.extend([triage])",
])
def test_handoffs_set_after_construction(tmp_path, update):
    result = _parse(tmp_path, f'''
billing = Agent(name="Billing")
triage = Agent(name="Triage", handoffs=[handoff(agent=billing)])
{update}
''')
    assert _edges(result, EdgeKind.CALL) == [("billing", "triage"), ("triage", "billing")]
    assert result.unresolved == []


def test_a_generic_agent_is_an_agent(tmp_path):
    result = _parse(tmp_path, 'agent = Agent[Context](name="A", tools=[run])')
    assert _edges(result, EdgeKind.DELEGATION) == [("agent", "run")]


@pytest.mark.parametrize("cls,capability,source", [
    ("WebSearchTool", None, SourceCategory.UNTRUSTED_EXTERNAL),
    ("FileSearchTool", None, SourceCategory.UNTRUSTED_EXTERNAL),
    ("CodeInterpreterTool", Capability.CODE_EXEC, None),
    ("LocalShellTool", Capability.CODE_EXEC, None),
    ("ShellTool", Capability.CODE_EXEC, None),
    ("ApplyPatchTool", Capability.FILE_WRITE, None),
    ("ComputerTool", Capability.CODE_EXEC, SourceCategory.UNTRUSTED_EXTERNAL),
])
def test_built_in_tools_are_classified_by_class(tmp_path, cls, capability, source):  # D25
    result = _parse(tmp_path, f'agent = Agent(name="A", tools=[{cls}()])')
    tool = classify_node(next(n for n in result.nodes if n.id == cls))
    if capability is not None:
        assert capability in tool.capabilities
    assert Capability.NETWORK_EGRESS not in tool.capabilities
    assert tool.source_category is (source or SourceCategory.TRUSTED_INTERNAL)
