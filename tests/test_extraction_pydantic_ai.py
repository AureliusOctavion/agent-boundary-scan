"""Pydantic AI parser (roadmap Phase 2). API verified against pydantic-ai-slim 2.79.0.

Patterns: `Agent(model, tools=[...], toolsets=[...])`, `@agent.tool` (first parameter is the
injected RunContext, not model input) and `@agent.tool_plain`, `Tool(func, requires_approval=True)`
and `ApprovalRequiredToolset` (human approval, D10), agent delegation from inside a tool
(`other_agent.run(...)`), and external toolsets (MCP servers) reported as unresolved.
"""

from agent_boundary_scan.extraction import parse_python_source
from agent_boundary_scan.ir import EdgeKind
from agent_boundary_scan.pipeline import scan_path

_HEAD = "import subprocess, requests\nfrom pydantic_ai import Agent, RunContext, Tool\n"


def _write(tmp_path, body):
    p = tmp_path / "app.py"
    p.write_text(_HEAD + body, encoding="utf-8")
    return p


def _nodes(result):
    return {n.id: n for n in result.nodes}


def _delegations(result):
    return {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.DELEGATION}


def _rules(result, sink):
    return sorted(f.rule_id for f in result.findings if f.sink_id == sink)


def test_tools_kwarg_and_tool_wrapper(tmp_path):
    result = parse_python_source(_write(tmp_path, '''
def fetch(url: str) -> str:
    return requests.get(url).text
def run_shell(cmd: str) -> str:
    return subprocess.run(cmd, shell=True).stdout
agent = Agent("openai:gpt-5", tools=[fetch, Tool(run_shell, takes_ctx=False)])
'''))
    nodes = _nodes(result)
    assert nodes["agent"].provenance.origin == "pydantic_ai"
    assert _delegations(result) == {("agent", "fetch"), ("agent", "run_shell")}
    assert any(c.qualified_name == "subprocess.run" for c in nodes["run_shell"].detected_calls)


def test_decorated_tools_and_run_context_is_not_input(tmp_path):
    p = _write(tmp_path, '''
agent = Agent("openai:gpt-5", deps_type=str)

@agent.tool_plain
def fetch(url: str) -> str:
    return requests.get(url).text

@agent.tool
def run_shell(ctx: RunContext[str], cmd: str) -> str:
    return subprocess.run(cmd, shell=True).stdout

@agent.tool
def show_deps(ctx: RunContext[str]) -> str:
    return subprocess.run(ctx.deps, shell=True).stdout
''')
    result = scan_path(p)
    assert _rules(result, "run_shell") == ["confused-deputy", "tool-injection"]
    # ctx is injected by the framework, not chosen by the model: not a tool-injection.
    assert "tool-injection" not in _rules(result, "show_deps")


def test_requires_approval_is_a_human_in_the_loop_boundary(tmp_path):
    result = scan_path(_write(tmp_path, '''
agent = Agent("openai:gpt-5")

@agent.tool_plain
def fetch(url: str) -> str:
    return requests.get(url).text

@agent.tool_plain(requires_approval=True)
def run_shell(cmd: str) -> str:
    return subprocess.run(cmd, shell=True).stdout

other = Agent("openai:gpt-5", tools=[fetch, Tool(run_shell, requires_approval=True)])
'''))
    assert _rules(result, "run_shell") == []


def test_approval_required_toolset_and_function_toolset(tmp_path):
    p = _write(tmp_path, '''
from pydantic_ai.toolsets import FunctionToolset, ApprovalRequiredToolset

def fetch(url: str) -> str:
    return requests.get(url).text
def run_shell(cmd: str) -> str:
    return subprocess.run(cmd, shell=True).stdout
def delete_all(path: str) -> None:
    subprocess.run(["rm", "-rf", path])

web = FunctionToolset([fetch])
risky = ApprovalRequiredToolset(FunctionToolset([delete_all]))
agent = Agent("openai:gpt-5", toolsets=[web, FunctionToolset(tools=[run_shell]), risky])
''')
    result = scan_path(p)
    assert _rules(result, "run_shell") == ["confused-deputy", "tool-injection"]
    assert _rules(result, "delete_all") == []
    nodes = _nodes(parse_python_source(p))
    assert nodes["delete_all"].is_interrupt_point


def test_external_toolset_is_reported(tmp_path):
    result = parse_python_source(_write(tmp_path, '''
from pydantic_ai.mcp import MCPServerStdio
server = MCPServerStdio("python", args=["server.py"])
agent = Agent("openai:gpt-5", toolsets=[server])
'''))
    assert [u.kind for u in result.unresolved] == ["external_toolset"]


def test_agent_called_from_a_tool_is_delegation(tmp_path):
    result = parse_python_source(_write(tmp_path, '''
helper = Agent("openai:gpt-5", tools=[])
boss = Agent("openai:gpt-5")

@boss.tool
async def ask_helper(ctx: RunContext[None], question: str) -> str:
    r = await helper.run(question, usage=ctx.usage)
    return r.output
'''))
    edges = {(e.source, e.target, e.kind) for e in result.edges}
    assert ("boss", "ask_helper", EdgeKind.DELEGATION) in edges
    assert ("ask_helper", "helper", EdgeKind.CALL) in edges


def test_not_a_pydantic_ai_file(tmp_path):
    p = tmp_path / "other.py"
    p.write_text("from crewai import Agent\nagent = Agent(role='r', goal='g', backstory='b')\n",
                 encoding="utf-8")
    assert all(n.provenance.origin != "pydantic_ai" for n in parse_python_source(p).nodes)
