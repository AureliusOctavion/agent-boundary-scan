"""Google ADK parser (roadmap Phase 2). API verified against google-adk 2.16.0.

Patterns: `Agent`/`LlmAgent(name=..., tools=[...], sub_agents=[...], code_executor=...)`,
workflow agents (`SequentialAgent`, `ParallelAgent`, `LoopAgent`) with `sub_agents`,
`FunctionTool(func, require_confirmation=True)` (human approval, D10), `AgentTool(agent=...)`,
built-in `google_search` / `url_context` (untrusted web content), `before_tool_callback`
(declared guardrail, D5), and MCP toolsets as unresolved. `tool_context` is injected, not input.
"""

from agent_boundary_scan.extraction import parse_python_source
from agent_boundary_scan.ir import EdgeKind
from agent_boundary_scan.pipeline import scan_path

_HEAD = '''import subprocess, requests
from google.adk.agents import Agent, LlmAgent, SequentialAgent
from google.adk.tools import FunctionTool, google_search
from google.adk.tools.agent_tool import AgentTool
'''
_SHELL = '''
def run_shell(cmd: str, tool_context) -> str:
    return subprocess.run(cmd, shell=True).stdout
'''


def _write(tmp_path, body):
    p = tmp_path / "agent.py"
    p.write_text(_HEAD + body, encoding="utf-8")
    return p


def _edges(result, kind):
    return {(e.source, e.target) for e in result.edges if e.kind is kind}


def _rules(result, sink):
    return sorted(f.rule_id for f in result.findings if f.sink_id == sink)


def test_google_search_is_untrusted_and_reaches_a_shell_tool(tmp_path):
    p = _write(tmp_path, _SHELL + '''
root_agent = Agent(name="root", model="gemini-2.5-flash", tools=[google_search, run_shell])
''')
    result = parse_python_source(p)
    assert {n.provenance.origin for n in result.nodes} == {"google_adk"}
    assert _edges(result, EdgeKind.DELEGATION) == {("root_agent", "google_search"),
                                                   ("root_agent", "run_shell")}
    scanned = scan_path(p)
    assert _rules(scanned, "run_shell") == ["confused-deputy", "tool-injection"]
    cd = next(f for f in scanned.findings if f.rule_id == "confused-deputy")
    # google_search is a known untrusted source (MEDIUM), not just the keyword "search" (LOW).
    assert cd.confidence.value == "MEDIUM"


def test_tool_context_is_not_model_input(tmp_path):
    p = _write(tmp_path, '''
from google.adk.tools import ToolContext
def show(tool_context: ToolContext) -> str:
    return subprocess.run(tool_context.state["cmd"], shell=True).stdout
root_agent = Agent(name="root", model="m", tools=[show])
''')
    assert "tool-injection" not in _rules(scan_path(p), "show")


def test_require_confirmation_is_a_human_in_the_loop_boundary(tmp_path):
    p = _write(tmp_path, _SHELL + '''
root_agent = Agent(name="root", model="m",
                   tools=[google_search, FunctionTool(run_shell, require_confirmation=True)])
''')
    assert _rules(scan_path(p), "run_shell") == []


def test_before_tool_callback_is_a_declared_guardrail(tmp_path):
    p = _write(tmp_path, _SHELL + '''
def check_args(tool, args, tool_context):
    return None
root_agent = Agent(name="root", model="m", tools=[google_search, run_shell],
                   before_tool_callback=check_args)
''')
    assert _rules(scan_path(p), "run_shell") == []


def test_sub_agents_and_agent_tool(tmp_path):
    result = parse_python_source(_write(tmp_path, _SHELL + '''
researcher = LlmAgent(name="researcher", model="m", tools=[google_search])
operator = LlmAgent(name="operator", model="m", tools=[run_shell])
pipeline = SequentialAgent(name="pipeline", sub_agents=[researcher, operator])
root_agent = Agent(name="root", model="m", tools=[AgentTool(agent=pipeline)])
'''))
    delegations = _edges(result, EdgeKind.DELEGATION)
    assert {("pipeline", "researcher"), ("pipeline", "operator")} <= delegations
    assert ("root_agent", "pipeline") in _edges(result, EdgeKind.CALL)


def test_search_in_one_sub_agent_reaches_the_shell_in_another(tmp_path):
    p = _write(tmp_path, _SHELL + '''
researcher = LlmAgent(name="researcher", model="m", tools=[google_search])
operator = LlmAgent(name="operator", model="m", tools=[run_shell])
root_agent = SequentialAgent(name="pipeline", sub_agents=[researcher, operator])
''')
    cd = [f for f in scan_path(p).findings if f.rule_id == "confused-deputy"
          and f.sink_id == "run_shell"]
    assert cd and "google_search" in cd[0].sources


def test_code_executor_on_an_llm_agent(tmp_path):
    p = _write(tmp_path, '''
from google.adk.code_executors import BuiltInCodeExecutor
root_agent = Agent(name="root", model="m", tools=[google_search],
                   code_executor=BuiltInCodeExecutor())
''')
    findings = scan_path(p).findings
    assert any(f.rule_id == "confused-deputy" and "BuiltInCodeExecutor" in (f.sink_id or "")
               for f in findings)


def test_mcp_toolset_is_reported(tmp_path):
    result = parse_python_source(_write(tmp_path, '''
from google.adk.tools.mcp_tool import McpToolset
root_agent = Agent(name="root", model="m", tools=[McpToolset(connection_params=params)])
'''))
    assert [u.kind for u in result.unresolved] == ["external_toolset"]


def test_google_search_is_a_source_not_an_egress_sink(tmp_path):
    # Its query goes to Google's hosted grounding, a fixed endpoint, not an attacker-chosen URL.
    p = _write(tmp_path, '''
search_specialist = Agent(name="search_specialist", model="m", tools=[google_search])
''')
    assert scan_path(p).findings == []


def test_parent_and_sub_agent_are_not_a_delegation_cycle(tmp_path):
    p = _write(tmp_path, _SHELL + '''
worker = LlmAgent(name="worker", model="m", tools=[run_shell])
planner = LlmAgent(name="planner", model="m", sub_agents=[worker])
root_agent = LlmAgent(name="root", model="m", sub_agents=[planner])
''')
    assert not [f for f in scan_path(p).findings if f.rule_id == "cyclic-delegation"]


def test_sub_agent_imported_from_another_file_is_an_agent_ref(tmp_path):
    # D35: no longer a `cross_file_agent` gap at extraction; the pipeline resolves the ref and
    # reports `cross_file_agent` only when that fails.
    result = parse_python_source(_write(tmp_path, '''
from .sub_agents.research import research_agent
root_agent = Agent(name="root", model="m", sub_agents=[research_agent],
                   tools=[AgentTool(agent=research_agent)])
'''))
    assert result.unresolved == []
    assert [r.name for r in result.agent_refs] == ["research_agent"]
    assert {(e.source, e.target, e.kind.value) for e in result.edges} == {
        ("root_agent", "research_agent", "DELEGATION"),
        ("root_agent", "research_agent", "CALL"),
    }
