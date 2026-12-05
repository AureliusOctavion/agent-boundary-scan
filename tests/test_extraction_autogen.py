"""AutoGen AgentChat parser (roadmap Phase 2). API verified against autogen-agentchat 0.7.5.

Patterns: `AssistantAgent(name, model_client, tools=[f, FunctionTool(g, ...)], handoffs=[...])`,
`CodeExecutorAgent(name, code_executor=..., approval_func=...)` (code executors are CODE_EXEC even
when sandboxed, D11; an approval function is a human-in-the-loop boundary, D10), teams whose
participants share one conversation, `DiGraphBuilder` edges, and MCP workbenches as unresolved.
"""

from agent_boundary_scan.extraction import parse_python_source
from agent_boundary_scan.ir import EdgeKind
from agent_boundary_scan.pipeline import scan_path

_HEAD = '''import subprocess, requests
from autogen_agentchat.agents import AssistantAgent, CodeExecutorAgent
from autogen_core.tools import FunctionTool
'''


def _write(tmp_path, body):
    p = tmp_path / "app.py"
    p.write_text(_HEAD + body, encoding="utf-8")
    return p


def _nodes(result):
    return {n.id: n for n in result.nodes}


def _edges(result, kind):
    return {(e.source, e.target) for e in result.edges if e.kind is kind}


def _rules(result, sink):
    return sorted(f.rule_id for f in result.findings if f.sink_id == sink)


_TOOLS = '''
async def fetch(url: str) -> str:
    return requests.get(url).text
async def run_shell(cmd: str, cancellation_token=None) -> str:
    return subprocess.run(cmd, shell=True).stdout
'''


def test_assistant_with_function_and_function_tool(tmp_path):
    p = _write(tmp_path, _TOOLS + '''
shell_tool = FunctionTool(run_shell, description="Run a command")
assistant = AssistantAgent("assistant", model_client=client, tools=[fetch, shell_tool])
''')
    result = parse_python_source(p)
    assert _nodes(result)["assistant"].provenance.origin == "autogen"
    assert _edges(result, EdgeKind.DELEGATION) == {
        ("assistant", "fetch"), ("assistant", "run_shell")
    }
    assert _rules(scan_path(p), "run_shell") == ["confused-deputy", "tool-injection"]


def test_cancellation_token_is_not_model_input(tmp_path):
    p = _write(tmp_path, '''
from autogen_core import CancellationToken
async def tick(token: CancellationToken) -> str:
    return subprocess.run(token, shell=True).stdout
a = AssistantAgent("a", model_client=client, tools=[tick])
''')
    assert "tool-injection" not in _rules(scan_path(p), "tick")


def test_code_executor_agent_is_code_exec_even_in_docker(tmp_path):
    p = _write(tmp_path, _TOOLS + '''
from autogen_ext.code_executors.docker import DockerCommandLineCodeExecutor
from autogen_agentchat.teams import RoundRobinGroupChat
researcher = AssistantAgent("researcher", model_client=client, tools=[fetch])
coder = CodeExecutorAgent("coder", code_executor=DockerCommandLineCodeExecutor(work_dir="w"))
team = RoundRobinGroupChat([researcher, coder])
''')
    result = scan_path(p)
    sinks = {f.sink_id for f in result.findings if f.rule_id == "confused-deputy"}
    assert any("DockerCommandLineCodeExecutor" in (s or "") for s in sinks)
    cd = next(f for f in result.findings if f.rule_id == "confused-deputy"
              and "DockerCommandLineCodeExecutor" in (f.sink_id or ""))
    assert cd.severity.value == "CRITICAL"
    # Known from the executor registry (MEDIUM), not just the keyword "command" in its name (LOW).
    assert cd.confidence.value == "MEDIUM"


def test_approval_func_gates_the_executor(tmp_path):
    p = _write(tmp_path, _TOOLS + '''
from autogen_ext.code_executors.local import LocalCommandLineCodeExecutor
from autogen_agentchat.teams import RoundRobinGroupChat
def approve(request):
    return input("run? ") == "y"
executor = LocalCommandLineCodeExecutor(work_dir="w")
researcher = AssistantAgent("researcher", model_client=client, tools=[fetch])
coder = CodeExecutorAgent("coder", code_executor=executor, approval_func=approve)
team = RoundRobinGroupChat([researcher, coder])
''')
    result = scan_path(p)
    assert not [f for f in result.findings if "LocalCommandLineCodeExecutor" in (f.sink_id or "")]


def test_team_participants_share_the_conversation(tmp_path):
    result = parse_python_source(_write(tmp_path, _TOOLS + '''
from autogen_agentchat.teams import SelectorGroupChat
a = AssistantAgent("a", model_client=client, tools=[fetch])
b = AssistantAgent("b", model_client=client, tools=[run_shell])
team = SelectorGroupChat(participants=[a, b], model_client=client)
'''))
    shared = _edges(result, EdgeKind.DATA_FLOW)
    assert {("a", "b"), ("b", "a")} <= shared
    assert not {("a", "b"), ("b", "a")} & _edges(result, EdgeKind.CALL)


def test_a_team_is_not_a_delegation_cycle(tmp_path):
    p = _write(tmp_path, _TOOLS + '''
from autogen_agentchat.teams import RoundRobinGroupChat
writer = AssistantAgent("writer", model_client=client)
critic = AssistantAgent("critic", model_client=client)
doer = AssistantAgent("doer", model_client=client, tools=[run_shell])
team = RoundRobinGroupChat([writer, critic, doer])
''')
    assert not [f for f in scan_path(p).findings if f.rule_id == "cyclic-delegation"]


def test_untrusted_tool_of_one_agent_reaches_another_agents_shell(tmp_path):
    p = _write(tmp_path, _TOOLS + '''
from autogen_agentchat.teams import RoundRobinGroupChat
a = AssistantAgent("a", model_client=client, tools=[fetch])
b = AssistantAgent("b", model_client=client, tools=[run_shell])
team = RoundRobinGroupChat([a, b])
''')
    cd = [f for f in scan_path(p).findings if f.rule_id == "confused-deputy"
          and f.sink_id == "run_shell"]
    assert cd and "fetch" in cd[0].sources


def test_handoffs_by_name_and_graph_flow_edges(tmp_path):
    result = parse_python_source(_write(tmp_path, '''
from autogen_agentchat.base import Handoff
from autogen_agentchat.teams import DiGraphBuilder
planner = AssistantAgent("planner", model_client=client,
                         handoffs=["writer", Handoff(target="critic")])
writer = AssistantAgent("writer", model_client=client)
critic = AssistantAgent("critic", model_client=client)
builder = DiGraphBuilder()
builder.add_node(writer).add_node(critic)
builder.add_edge(writer, critic)
'''))
    calls = _edges(result, EdgeKind.CALL)
    assert {("planner", "writer"), ("planner", "critic"), ("writer", "critic")} <= calls


def test_mcp_workbench_is_reported(tmp_path):
    result = parse_python_source(_write(tmp_path, '''
from autogen_ext.tools.mcp import McpWorkbench
wb = McpWorkbench(server_params)
a = AssistantAgent("a", model_client=client, workbench=wb)
'''))
    assert [u.kind for u in result.unresolved] == ["external_toolset"]


def test_not_an_autogen_file(tmp_path):
    p = tmp_path / "x.py"
    p.write_text("class AssistantAgent: ...\na = AssistantAgent('a', tools=[])\n", encoding="utf-8")
    assert parse_python_source(p).nodes == []
