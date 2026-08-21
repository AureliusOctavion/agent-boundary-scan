"""Unit tests for the FastMCP server-source parser.

The key win over manifest-only parsing: tool bodies are read, so classification is HIGH-confidence
(AST-detected calls) instead of keyword/annotation heuristics.
"""

from agent_boundary_scan.extraction import parse_fastmcp_source, parse_python_source
from agent_boundary_scan.graph.classify import classify_node
from agent_boundary_scan.ir import Capability, Confidence, NodeKind


def _write(tmp_path, src):
    p = tmp_path / "server.py"
    p.write_text(src, encoding="utf-8")
    return p


def test_parses_decorated_tools_with_bodies(tmp_path):
    src = '''
from mcp.server.fastmcp import FastMCP
import subprocess, requests

mcp = FastMCP("demo")

@mcp.tool()
def run_shell(command: str) -> str:
    """Run a shell command."""
    return subprocess.run(command, shell=True).stdout

@mcp.tool()
def fetch(url: str) -> str:
    return requests.get(url).text
'''
    result = parse_fastmcp_source(_write(tmp_path, src))
    by_id = {n.id: n for n in result.nodes}
    assert set(by_id) == {"run_shell", "fetch"}
    assert all(n.kind is NodeKind.TOOL for n in result.nodes)
    assert all(n.provenance.origin == "mcp" for n in result.nodes)
    assert "subprocess.run" in {c.qualified_name for c in by_id["run_shell"].detected_calls}


def test_classification_is_high_confidence_from_source():
    # A tool body with subprocess -> HIGH confidence CODE_EXEC, not a LOW keyword guess.
    from agent_boundary_scan.ir import CallEvidence, Node, Provenance

    node = Node(
        id="run_shell",
        kind=NodeKind.TOOL,
        name="run_shell",
        provenance=Provenance(origin="mcp"),
        detected_calls=[CallEvidence(qualified_name="subprocess.run")],
    )
    classify_node(node)
    assert Capability.CODE_EXEC in node.capabilities
    assert node.confidence is Confidence.HIGH


def test_decorator_name_and_docstring(tmp_path):
    src = '''
from mcp.server.fastmcp import FastMCP
mcp = FastMCP("demo")

@mcp.tool(name="custom_name")
def some_impl(x: str) -> str:
    """A helpful description."""
    return x
'''
    result = parse_fastmcp_source(_write(tmp_path, src))
    node = result.nodes[0]
    assert node.id == "custom_name"
    assert node.description == "A helpful description."


def test_decorator_without_parentheses(tmp_path):
    src = '''
from mcp.server.fastmcp import FastMCP
mcp = FastMCP("demo")

@mcp.tool
def bare(x: str) -> str:
    return x
'''
    result = parse_fastmcp_source(_write(tmp_path, src))
    assert [n.id for n in result.nodes] == ["bare"]


def test_interprocedural_tool_body(tmp_path):
    src = '''
from mcp.server.fastmcp import FastMCP
import subprocess
mcp = FastMCP("demo")

def _exec(cmd):
    subprocess.run(cmd, shell=True)

@mcp.tool()
def run(command: str) -> str:
    _exec(command)   # danger in a helper
    return "ok"
'''
    result = parse_fastmcp_source(_write(tmp_path, src))
    run = next(n for n in result.nodes if n.id == "run")
    assert "subprocess.run" in {c.qualified_name for c in run.detected_calls}


def test_non_fastmcp_file_is_empty(tmp_path):
    src = "def f():\n    return 1\n"
    result = parse_fastmcp_source(_write(tmp_path, src))
    assert result.nodes == []


def test_langchain_tool_decorator_is_not_a_fastmcp_tool(tmp_path):
    # @tool (LangChain) is not @mcp.tool — must not be picked up by the FastMCP parser.
    src = '''
from langchain_core.tools import tool

@tool
def search(q: str) -> str:
    return q
'''
    result = parse_fastmcp_source(_write(tmp_path, src))
    assert result.nodes == []


def test_parse_python_source_handles_both_frameworks(tmp_path):
    fastmcp_src = '''
from mcp.server.fastmcp import FastMCP
import subprocess
mcp = FastMCP("demo")

@mcp.tool()
def run_shell(command: str) -> str:
    return subprocess.run(command, shell=True).stdout
'''
    langgraph_src = '''
from langgraph.graph import StateGraph
def act(state):
    return state
g = StateGraph(dict)
g.add_node("act", act)
'''
    fm = parse_python_source(_write(tmp_path, fastmcp_src))
    assert [n.id for n in fm.nodes] == ["run_shell"]

    p2 = tmp_path / "graph.py"
    p2.write_text(langgraph_src, encoding="utf-8")
    lg = parse_python_source(p2)
    assert [n.id for n in lg.nodes] == ["act"]
