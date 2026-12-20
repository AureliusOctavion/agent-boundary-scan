"""Phase 8a: agent lists changed after construction.

An agent's tools or sub-agents can be attached after the constructor runs: Google ADK
`boss.tools.append(AgentTool(agent=worker))`, `boss.sub_agents.append(w)`, OpenAI Agents
`a.tools.append(run)`. At run time the agent holds them exactly as if they were passed to the
constructor, so the oracle for every case is the same graph written with the constructor (the
step-0 controls): the same confused-deputy path, the same marks, and the same gap for an element
that cannot be read. A `.tools` change on an object that is not an agent is not agent wiring and
must add nothing.
"""

from pathlib import Path

import pytest

from agent_boundary_scan.extraction.google_adk import parse_google_adk_source
from agent_boundary_scan.extraction.openai_agents import parse_openai_agents_source
from agent_boundary_scan.pipeline import scan_path


def _write(root: Path, files: dict[str, str]) -> Path:
    for rel, source in files.items():
        (root / rel).write_text(source, encoding="utf-8")
    return root


def _paths(result) -> list[tuple[str, ...]]:
    return sorted(tuple(f.path) for f in result.findings if f.rule_id == "confused-deputy")


def _gaps(result) -> list[tuple[str, str, int]]:
    return sorted((u.kind, u.detail, u.line) for u in result.unresolved)


def _line_of(source: str, marker: str) -> int:
    lines = [i for i, text in enumerate(source.splitlines(), 1) if marker in text]
    assert len(lines) == 1, (marker, lines)
    return lines[0]


# --------------------------------------------------------------------------- OpenAI Agents

_OAI = '''\
import subprocess

from agents import Agent, WebSearchTool, function_tool


@function_tool
def run_shell(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


a = Agent(name="a", tools=[WebSearchTool()])
'''

OAI_TOOL_CHANGES = {
    "append": "a.tools.append(run_shell)",
    "insert": "a.tools.insert(0, run_shell)",
    "extend": "a.tools.extend([run_shell])",
    "assign": "a.tools = [WebSearchTool(), run_shell]",
    "+=": "a.tools += [run_shell]",
    "self-concat": "a.tools = a.tools + [run_shell]",
    "self-splat": "a.tools = [*a.tools, run_shell]",
}


@pytest.mark.parametrize("change", sorted(OAI_TOOL_CHANGES))
def test_openai_tools_changed_later_are_read(tmp_path, change):
    root = _write(tmp_path, {"app.py": _OAI + OAI_TOOL_CHANGES[change] + "\n"})
    result = scan_path(root)
    assert ("WebSearchTool", "a", "run_shell") in _paths(result), _paths(result)
    assert _gaps(result) == []  # the list's own earlier contents are not a gap


def test_openai_appended_tool_keeps_its_approval(tmp_path):
    source = _OAI.replace("@function_tool\n", "@function_tool(needs_approval=True)\n")
    root = _write(tmp_path, {"app.py": source + "a.tools.append(run_shell)\n"})
    extraction = parse_openai_agents_source(root / "app.py")
    shell = next(n for n in extraction.nodes if n.id == "run_shell")
    assert shell.is_interrupt_point
    assert _paths(scan_path(root)) == []


def test_openai_handoffs_augmented_are_read(tmp_path):
    source = _OAI + 'b = Agent(name="b", tools=[run_shell])\nc = Agent(name="c")\n'
    source += "c.handoffs += [b]\n"
    extraction = parse_openai_agents_source(_write(tmp_path, {"app.py": source}) / "app.py")
    assert ("c", "b") in {(e.source, e.target) for e in extraction.edges}


OAI_UNREADABLE = {
    "subscript element": ('a.tools.append(registry["shell"])', "dynamic_tool_ref",
                          "registry['shell']"),
    "call result": ("a.tools.extend(load_tools())", "dynamic_tool_list", "load_tools()"),
    "hosted MCP": ('a.tools.append(HostedMCPTool(tool_config={}))', "external_toolset",
                   "HostedMCPTool(tool_config={})"),
}


@pytest.mark.parametrize("case", sorted(OAI_UNREADABLE))
def test_openai_unreadable_element_is_a_gap_at_the_mutation(tmp_path, case):
    line_src, kind, detail = OAI_UNREADABLE[case]
    source = _OAI + "registry = {}\n" + line_src + "\n"
    extraction = parse_openai_agents_source(_write(tmp_path, {"app.py": source}) / "app.py")
    assert (kind, detail, _line_of(source, line_src)) in _gaps(extraction), _gaps(extraction)


def test_openai_as_tool_appended_delegates_to_the_agent(tmp_path):
    source = _OAI.replace('a = Agent(name="a", tools=[WebSearchTool()])',
                          'w = Agent(name="w", tools=[run_shell])\n'
                          'a = Agent(name="a", tools=[WebSearchTool()])')
    source += 'a.tools.append(w.as_tool(tool_name="work", tool_description="d"))\n'
    result = scan_path(_write(tmp_path, {"app.py": source}))
    assert ("WebSearchTool", "a", "work", "w", "run_shell") in _paths(result), _paths(result)


# --------------------------------------------------------------------------- Google ADK

_ADK = '''\
import subprocess

from google.adk.agents import Agent
from google.adk.tools import FunctionTool, google_search
from google.adk.tools.agent_tool import AgentTool


def run_shell(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


worker = Agent(name="worker", model="m", tools=[run_shell])
boss = Agent(name="boss", model="m", tools=[google_search])
'''

_THROUGH_WORKER = ("google_search", "boss", "worker", "run_shell")
_DIRECT = ("google_search", "boss", "run_shell")

ADK_CHANGES = {
    "tools append AgentTool": ("boss.tools.append(AgentTool(agent=worker))", _THROUGH_WORKER),
    "tools insert AgentTool": ("boss.tools.insert(0, AgentTool(worker))", _THROUGH_WORKER),
    "tools extend AgentTool": ("boss.tools.extend([AgentTool(agent=worker)])", _THROUGH_WORKER),
    "tools assign AgentTool": ("boss.tools = [google_search, AgentTool(agent=worker)]",
                               _THROUGH_WORKER),
    "tools += AgentTool": ("boss.tools += [AgentTool(agent=worker)]", _THROUGH_WORKER),
    "tools append AgentTool variable": ("wt = AgentTool(agent=worker)\nboss.tools.append(wt)",
                                        _THROUGH_WORKER),
    "tools append function": ("boss.tools.append(run_shell)", _DIRECT),
    "tools append FunctionTool": ("boss.tools.append(FunctionTool(run_shell))", _DIRECT),
    "tools self-concat": ("boss.tools = boss.tools + [run_shell]", _DIRECT),
    "sub_agents append": ("boss.sub_agents.append(worker)", _THROUGH_WORKER),
    "sub_agents insert": ("boss.sub_agents.insert(0, worker)", _THROUGH_WORKER),
    "sub_agents extend": ("boss.sub_agents.extend([worker])", _THROUGH_WORKER),
    "sub_agents assign": ("boss.sub_agents = [worker]", _THROUGH_WORKER),
    "sub_agents +=": ("boss.sub_agents += [worker]", _THROUGH_WORKER),
}


@pytest.mark.parametrize("change", sorted(ADK_CHANGES))
def test_adk_lists_changed_later_are_read(tmp_path, change):
    line_src, expected = ADK_CHANGES[change]
    result = scan_path(_write(tmp_path, {"app.py": _ADK + line_src + "\n"}))
    assert expected in _paths(result), _paths(result)
    assert _gaps(result) == []


def test_adk_appended_confirmation_is_an_interrupt_point(tmp_path):
    source = _ADK + "boss.tools.append(FunctionTool(run_shell, require_confirmation=True))\n"
    source = source.replace("tools=[run_shell]", "tools=[]")  # only the appended wrapper
    extraction = parse_google_adk_source(_write(tmp_path, {"app.py": source}) / "app.py")
    shell = next(n for n in extraction.nodes if n.id == "run_shell")
    assert shell.is_interrupt_point
    assert ("boss", "run_shell") in {(e.source, e.target) for e in extraction.edges}


ADK_UNREADABLE = {
    "subscript tool": ('boss.tools.append(registry["shell"])', "dynamic_tool_ref",
                       "registry['shell']"),
    "call result tools": ("boss.tools.extend(load_tools())", "dynamic_tool_list", "load_tools()"),
    "AgentTool of unknown": ("boss.tools.append(AgentTool(agent=registry.w))", "dynamic_tool_ref",
                             "AgentTool(agent=registry.w)"),
    "toolset": ("boss.tools.append(McpToolset(connection_params=p))", "external_toolset",
                "McpToolset(connection_params=p)"),
    "sub_agent call": ("boss.sub_agents.append(make_agent())", "dynamic_sub_agent",
                       "make_agent()"),
    "sub_agents call result": ("boss.sub_agents.extend(load_agents())", "dynamic_sub_agent",
                               "load_agents()"),
    "sub_agents assigned call": ("boss.sub_agents = load_agents()", "dynamic_sub_agent",
                                 "load_agents()"),
}


@pytest.mark.parametrize("case", sorted(ADK_UNREADABLE))
def test_adk_unreadable_element_is_a_gap_at_the_mutation(tmp_path, case):
    line_src, kind, detail = ADK_UNREADABLE[case]
    source = _ADK + "registry = {}\n" + line_src + "\n"
    extraction = parse_google_adk_source(_write(tmp_path, {"app.py": source}) / "app.py")
    assert (kind, detail, _line_of(source, line_src)) in _gaps(extraction), _gaps(extraction)


def test_adk_callback_set_later_guards_the_agents_tools(tmp_path):
    source = _ADK + "boss.tools.append(run_shell)\n"
    guarded = source + "boss.before_tool_callback = check\n"
    extraction = parse_google_adk_source(_write(tmp_path, {"app.py": guarded}) / "app.py")
    marks = {n.id: n.has_sdk_guardrail for n in extraction.nodes}
    assert marks["boss"] and marks["run_shell"] and marks["google_search"]
    assert not marks["worker"]


def test_adk_callback_set_to_none_later_guards_nothing(tmp_path):
    source = _ADK + "boss.tools.append(run_shell)\nboss.before_tool_callback = None\n"
    extraction = parse_google_adk_source(_write(tmp_path, {"app.py": source}) / "app.py")
    assert not any(n.has_sdk_guardrail for n in extraction.nodes)


# --------------------------------------------------------------------------- non-agent receivers

NON_AGENT = {
    "openai": (parse_openai_agents_source, _OAI, [
        "holder = Registry()\nholder.tools.append(run_shell)",
        "holder.tools = [run_shell]",
        "holder.tools += [run_shell]",
        "class Box:\n    def add(self):\n        self.tools.extend([run_shell])",
    ]),
    "adk": (parse_google_adk_source, _ADK, [
        "holder = Registry()\nholder.tools.append(run_shell)",
        "holder.sub_agents.append(worker)",
        "holder.tools = [AgentTool(agent=worker)]",
        "class Box:\n    def add(self):\n        self.sub_agents += [make()]",
    ]),
}


@pytest.mark.parametrize("framework", sorted(NON_AGENT))
def test_a_non_agent_receiver_adds_no_node_edge_or_gap(tmp_path, framework):
    parse, base, changes = NON_AGENT[framework]
    (tmp_path / "base.py").write_text(base, encoding="utf-8")
    before = parse(tmp_path / "base.py")
    (tmp_path / "changed.py").write_text(base + "\n".join(changes) + "\n", encoding="utf-8")
    after = parse(tmp_path / "changed.py")
    assert sorted(n.id for n in after.nodes) == sorted(n.id for n in before.nodes)
    assert sorted((e.source, e.target) for e in after.edges) == \
        sorted((e.source, e.target) for e in before.edges)
    assert [u.kind for u in after.unresolved] == [u.kind for u in before.unresolved]


# --------------------------------------------------------------------------- imported agents (D35)

_OAI_WORKERS = '''\
from agents import Agent

worker = Agent(name="worker")
'''

_OAI_MAIN = '''\
import subprocess

import requests
from agents import Agent, function_tool

from workers import worker


@function_tool
def fetch(url: str) -> str:
    return requests.get(url).text


@function_tool
def run_shell(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


triage = Agent(name="triage", tools=[fetch], handoffs=[worker])
worker.tools.append(run_shell)
'''


def test_openai_tool_appended_to_an_imported_agent_is_its_tool(tmp_path):
    result = scan_path(_write(tmp_path, {"workers.py": _OAI_WORKERS, "main.py": _OAI_MAIN}))
    assert ("fetch", "triage", "worker", "run_shell") in _paths(result), _paths(result)
    assert [u for u in result.unresolved
            if u.kind in ("cross_file_agent", "undeclared_node")] == []


_ADK_WORKERS = '''\
import subprocess

from google.adk.agents import Agent


def run_shell(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


worker = Agent(name="worker", model="m", tools=[run_shell])
idle = Agent(name="idle", model="m")
'''

_ADK_MAIN = '''\
import subprocess

from google.adk.agents import Agent
from google.adk.tools import google_search

from workers import idle, worker


def write_file(path: str, text: str) -> None:
    with open(path, "w") as fh:
        fh.write(text)


root = Agent(name="root", model="m", tools=[google_search], sub_agents=[idle])
root.sub_agents.append(worker)
idle.tools.append(write_file)
'''


def test_adk_lists_changed_across_files_follow_the_imported_agents(tmp_path):
    result = scan_path(_write(tmp_path, {"workers.py": _ADK_WORKERS, "main.py": _ADK_MAIN}))
    paths = _paths(result)
    assert ("google_search", "root", "worker", "run_shell") in paths, paths  # sub_agents.append
    assert ("google_search", "root", "idle", "write_file") in paths, paths  # imported .tools
    assert [u for u in result.unresolved
            if u.kind in ("cross_file_agent", "undeclared_node")] == []


# --------------------------------------------------------------------------- list variables

# A tool list held in a variable and mutated before the constructor reads it is the shared
# `ListIndex` path (common.py): the literal part is linked and the rest is a gap, not silence.
# Documented here; this behaviour predates Phase 8a.
LIST_VARIABLE = {
    "openai": (parse_openai_agents_source, '''\
from agents import Agent, WebSearchTool, function_tool

@function_tool
def run_shell(cmd: str) -> str:
    return cmd

tools = [WebSearchTool()]
tools.append(run_shell)
a = Agent(name="a", tools=tools)
'''),
    "adk": (parse_google_adk_source, '''\
from google.adk.agents import Agent
from google.adk.tools import google_search

def run_shell(cmd: str) -> str:
    return cmd

tools = [google_search]
tools.append(run_shell)
a = Agent(name="a", model="m", tools=tools)
'''),
}


@pytest.mark.parametrize("framework", sorted(LIST_VARIABLE))
def test_a_mutated_list_variable_is_reported(tmp_path, framework):
    parse, source = LIST_VARIABLE[framework]
    extraction = parse(_write(tmp_path, {"app.py": source}) / "app.py")
    assert ("dynamic_tool_list", "tools (modified after assignment)") in \
        {(u.kind, u.detail) for u in extraction.unresolved}
