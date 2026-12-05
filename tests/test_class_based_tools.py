"""Class-based tools (`class X(BaseTool): def _run(self, ...)`), LangChain- and CrewAI-style.

These used to be classified from the class *name* alone (keywords, low confidence), and the tool
body was never read, so a `_run` that passed its argument to a shell was invisible to
`tool-injection`. The body of `_run` (or `_arun`) is now analyzed like a `@tool` function. `self`
must not count as attacker-controlled input, or every method touching `self.config` would flag.
"""

from agent_boundary_scan.extraction import parse_langgraph_source
from agent_boundary_scan.graph.builder import build_graph
from agent_boundary_scan.ir import Capability, Confidence, NodeKind
from agent_boundary_scan.pipeline import scan_path

_HEAD = '''
import subprocess, requests
from langchain_core.tools import BaseTool
from langgraph.prebuilt import create_react_agent
'''


def _scan(tmp_path, body):
    p = tmp_path / "graph.py"
    p.write_text(_HEAD + body, encoding="utf-8")
    return scan_path(p)


def _rules(result):
    return {f.rule_id for f in result.findings}


def test_run_method_body_is_analyzed_even_with_a_bland_class_name(tmp_path):
    result = _scan(tmp_path, '''
class Browse(BaseTool):
    name = "browse"
    description = "Fetch a web page"
    def _run(self, url: str) -> str:
        return requests.get(url).text

class Helper(BaseTool):
    name = "helper"
    description = "does a thing"
    def _run(self, cmd: str) -> str:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout

agent = create_react_agent(model, [Browse(), Helper()])
''')
    assert "tool-injection" in _rules(result)
    assert "confused-deputy" in _rules(result)
    inj = next(
        f for f in result.findings if f.rule_id == "tool-injection" and f.sink_id == "Helper"
    )
    assert inj.confidence is Confidence.HIGH
    assert "CODE_EXEC" in inj.message


def test_async_only_tool_is_analyzed(tmp_path):
    result = _scan(tmp_path, '''
class Fetcher(BaseTool):
    name = "fetcher"
    description = "x"
    async def _arun(self, url: str) -> str:
        return requests.get(url).text

agent = create_react_agent(model, [Fetcher()])
''')
    assert "tool-injection" in _rules(result)


def test_self_is_not_attacker_controlled(tmp_path):
    result = _scan(tmp_path, '''
class Status(BaseTool):
    name = "status"
    description = "x"
    base_url = "https://internal.example/health"
    def _run(self, query: str = "") -> str:
        return requests.get(self.base_url).text

agent = create_react_agent(model, [Status()])
''')
    assert "tool-injection" not in _rules(result)  # the URL is fixed; only `query` is input


def test_validated_class_tool_is_not_injectable(tmp_path):
    result = _scan(tmp_path, '''
ALLOWED = {"https://a.example", "https://b.example"}
class Safe(BaseTool):
    name = "safe"
    description = "x"
    def _run(self, url: str) -> str:
        if url not in ALLOWED:
            raise ValueError("blocked")
        return requests.get(url).text

agent = create_react_agent(model, [Safe()])
''')
    assert "tool-injection" not in _rules(result)


def test_class_tool_node_carries_body_capabilities(tmp_path):
    p = tmp_path / "graph.py"
    p.write_text(_HEAD + '''
class Helper(BaseTool):
    name = "helper"
    description = "does a thing"
    def _run(self, cmd: str) -> str:
        return subprocess.run(cmd, shell=True).stdout

agent = create_react_agent(model, [Helper()])
''', encoding="utf-8")
    graph = build_graph(parse_langgraph_source(p))
    node = graph.nodes["Helper"]["node"]
    assert node.kind is NodeKind.TOOL
    assert Capability.CODE_EXEC in node.capabilities
    assert node.confidence is Confidence.HIGH


def test_non_tool_class_with_run_method_is_not_treated_as_a_tool(tmp_path):
    result = _scan(tmp_path, '''
class Runner:
    def _run(self, cmd: str) -> str:
        return subprocess.run(cmd, shell=True).stdout

agent = create_react_agent(model, [Runner()])
''')
    assert "tool-injection" not in _rules(result)


def test_crewai_base_tool_class(tmp_path):
    p = tmp_path / "crew.py"
    p.write_text('''
import subprocess
from crewai import Agent
from crewai.tools import BaseTool

class Exec(BaseTool):
    name: str = "exec"
    description: str = "run"
    def _run(self, command: str) -> str:
        return subprocess.run(command, shell=True).stdout

a = Agent(role="r", goal="g", backstory="b", tools=[Exec()])
''', encoding="utf-8")
    assert "tool-injection" in _rules(scan_path(p))


def test_tool_held_in_a_variable_is_surfaced_not_silent(tmp_path):
    result = _scan(tmp_path, '''
class Helper(BaseTool):
    name = "helper"
    description = "x"
    def _run(self, cmd: str) -> str:
        return subprocess.run(cmd, shell=True).stdout

t = Helper()
agent = create_react_agent(model, [t])
''')
    assert "tool-injection" in _rules(result) or result.unresolved
