"""Tool lists held in a variable (`tools = [...]; create_react_agent(model, tools)`).

This is the most common way real code wires tools, and it used to be reported as "unresolved",
which let a scan of a graph with a shell tool exit clean. These tests pin down what is now resolved
and, just as important, what must stay Unresolved rather than be guessed (the false-negative
direction).
"""

from agent_boundary_scan.extraction import (
    parse_crewai_source,
    parse_langgraph_source,
    parse_openai_agents_source,
)
from agent_boundary_scan.ir import EdgeKind
from agent_boundary_scan.pipeline import scan_path

_TOOLS = '''
import subprocess
def run_shell(cmd):
    return subprocess.run(cmd, shell=True)
def search_web(q):
    return requests.get(q).text
'''


def _write(tmp_path, src):
    p = tmp_path / "graph.py"
    p.write_text(src, encoding="utf-8")
    return p


def _tool_ids(result):
    return {e.target for e in result.edges if e.kind is EdgeKind.DELEGATION}


def _unresolved(result):
    return [u.kind for u in result.unresolved]


def test_variable_list_with_create_react_agent(tmp_path):
    src = _TOOLS + "tools = [run_shell, search_web]\nagent = create_react_agent(model, tools)\n"
    result = parse_langgraph_source(_write(tmp_path, src))
    assert _tool_ids(result) == {"run_shell", "search_web"}
    assert _unresolved(result) == []


def test_variable_list_with_tools_keyword(tmp_path):
    src = _TOOLS + "tools = [run_shell]\nagent = create_agent(model, tools=tools)\n"
    result = parse_langgraph_source(_write(tmp_path, src))
    assert _tool_ids(result) == {"run_shell"}


def test_variable_tuple(tmp_path):
    src = _TOOLS + "tools = (run_shell, search_web)\nagent = create_react_agent(model, tools)\n"
    assert _tool_ids(parse_langgraph_source(_write(tmp_path, src))) == {"run_shell", "search_web"}


def test_variable_list_with_toolnode_and_bind_tools(tmp_path):
    src = _TOOLS + '''
tools = [run_shell, search_web]
def agent(state):
    return llm.bind_tools(tools).invoke(state)
g = StateGraph(dict)
g.add_node("agent", agent)
g.add_node("tools", ToolNode(tools))
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    owners = {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.DELEGATION}
    assert {("agent", "run_shell"), ("tools", "run_shell"), ("tools", "search_web")} <= owners
    assert _unresolved(result) == []


def test_concatenated_and_splatted_lists(tmp_path):
    src = _TOOLS + '''
base = [run_shell]
extra = [search_web]
tools = base + extra
agent = create_react_agent(model, [*base, *extra])
agent2 = create_react_agent(model, tools)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    assert _tool_ids(result) == {"run_shell", "search_web"}
    assert _unresolved(result) == []


def test_function_call_result_stays_unresolved(tmp_path):
    src = "tools = load_tools()\nagent = create_react_agent(model, tools)\n"
    result = parse_langgraph_source(_write(tmp_path, src))
    assert _unresolved(result) == ["dynamic_tool_list"]


def test_mutated_list_links_literal_part_but_reports_unresolved(tmp_path):
    src = _TOOLS + '''
tools = [run_shell]
tools.append(load_extra_tool())
agent = create_react_agent(model, tools)
'''
    result = parse_langgraph_source(_write(tmp_path, src))
    assert _tool_ids(result) == {"run_shell"}  # the visible part is still analyzed...
    assert _unresolved(result) == ["dynamic_tool_list"]  # ...and the gap is not silent


def test_augmented_and_reassigned_lists_are_flagged(tmp_path):
    for body in ("tools += [x]", "tools = filter_tools(tools)"):
        src = _TOOLS + f"tools = [run_shell]\n{body}\nagent = create_react_agent(model, tools)\n"
        result = parse_langgraph_source(_write(tmp_path, src))
        assert "run_shell" in _tool_ids(result), body
        assert "dynamic_tool_list" in _unresolved(result), body


def test_self_referential_list_does_not_loop(tmp_path):
    src = _TOOLS + "tools = [run_shell]\ntools = tools + [search_web]\n" \
        "agent = create_react_agent(model, tools)\n"
    result = parse_langgraph_source(_write(tmp_path, src))
    assert "dynamic_tool_list" in _unresolved(result)


def test_comprehension_list_stays_unresolved(tmp_path):
    src = "tools = [t for t in registry]\nagent = create_react_agent(model, tools)\n"
    result = parse_langgraph_source(_write(tmp_path, src))
    assert _tool_ids(result) == set()
    assert "dynamic_tool_list" in _unresolved(result)


def test_openai_agents_variable_tools(tmp_path):
    src = "from agents import Agent\n" + _TOOLS + '''
tools = [run_shell, search_web]
agent = Agent(name="a", tools=tools)
'''
    assert _tool_ids(parse_openai_agents_source(_write(tmp_path, src))) == {
        "run_shell",
        "search_web",
    }


def test_crewai_variable_tools(tmp_path):
    src = "from crewai import Agent\n" + _TOOLS + '''
tools = [run_shell]
a = Agent(role="r", goal="g", backstory="b", tools=tools)
'''
    assert _tool_ids(parse_crewai_source(_write(tmp_path, src))) == {"run_shell"}


def test_end_to_end_variable_tools_are_flagged(tmp_path):
    """Headline regression: shell + web tools wired via a variable must not scan clean."""
    src = '''
import subprocess, requests
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

@tool
def fetch_url(url: str) -> str:
    """Fetch a web page."""
    return requests.get(url).text

@tool
def run_shell(cmd: str) -> str:
    """Run a shell command."""
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout

tools = [fetch_url, run_shell]
agent = create_react_agent(model, tools)
'''
    result = scan_path(_write(tmp_path, src))
    rules = {f.rule_id for f in result.findings}
    assert "confused-deputy" in rules
    assert "tool-injection" in rules
