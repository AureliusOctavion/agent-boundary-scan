"""Fixture-based validation suite (DESIGN.md §9).

The anti-false-negative / anti-false-positive harness: every fixture in fixtures/vulnerable/ must
flag its intended rule, and every fixture in fixtures/safe/ (each with a real approval/validation
step or an inherently benign shape) must produce no findings at all.
"""

from pathlib import Path

import pytest

from agent_boundary_scan.extraction import typescript
from agent_boundary_scan.pipeline import scan_path

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

# fixture filename -> the rule it is designed to trigger
VULNERABLE = {
    "confused_deputy_langgraph.py": "confused-deputy",
    "interprocedural_langgraph.py": "confused-deputy",
    "lethal_trifecta_mcp.json": "lethal-trifecta",
    "cyclic_delegation_langgraph.py": "cyclic-delegation",
    "command_handoff_cycle_langgraph.py": "cyclic-delegation",
    "guardrail_only_langgraph.py": "guardrail-only",
    "fastmcp_server.py": "confused-deputy",
    "openai_agents_handoff.py": "confused-deputy",
    "crewai_crew.py": "confused-deputy",
    "tool_injection_fastmcp.py": "tool-injection",
    "class_based_tool_langgraph.py": "tool-injection",
    "cross_file_app": "tool-injection",  # a directory: tools in one file, agent in another
    "pydantic_ai_agent.py": "confused-deputy",
    "autogen_team.py": "confused-deputy",
    "google_adk_agent.py": "confused-deputy",
    "mcp_server_typescript.ts": "confused-deputy",
    "mcp_typescript_app": "tool-injection",  # a directory: registration, schema and body apart
    # Directories: one server, tools registered in different files (D17).
    "fastmcp_split_server": "lethal-trifecta",
    "mcp_typescript_split_server": "lethal-trifecta",
    # LangGraph.js agent, tools in other files (Phase 4a).
    "langgraph_js_agent": "confused-deputy",
    "ai_sdk_chat_route": "confused-deputy",
    # OpenAI Agents JS: web search -> agent.asTool -> shell (Phase 4c, D25-D27).
    "openai_agents_js_research": "confused-deputy",
    # SDK tool runners (Phase 5a, D28, D29): server web search -> a file-writing @beta_tool; a
    # browser toolset subclass in another file -> a shell betaZodTool.
    "anthropic_tool_runner.py": "confused-deputy",
    "sdk_runner_ts": "confused-deputy",
    # Hand-rolled loops (Phase 5b, D30, D3): a fetched page -> a shell run through a dispatch dict;
    # server web search -> a file write in an `if` branch.
    "openai_raw_loop.py": "confused-deputy",
    "anthropic_raw_loop.py": "confused-deputy",
    # Node actions 1.5 left empty (Phase 6a, D32): a ToolNode variable, partial, RunnableCallable
    # and a lambda, each reached from a fetched page.
    "langgraph_hidden_actions.py": "confused-deputy",
    # Compiled subgraphs (Phase 6b, D34): a fetched ticket reaches a shell inside a subgraph used
    # as a node (same file, imported, TypeScript) or run from a node body with `.invoke(...)`.
    "langgraph_subgraph.py": "confused-deputy",
    "langgraph_subgraph_imported": "confused-deputy",
    "langgraph_subgraph_invoke.py": "confused-deputy",
    "langgraph_subgraph_ts": "confused-deputy",
    # Imported agents (Phase 6c, D35): a fetched ticket reaches a shell tool of an agent defined in
    # another file, through a handoff, a sub-agent, a crew coworker, a team, or an agent run.
    "imported_agents_openai": "confused-deputy",
    "imported_agents_adk": "confused-deputy",
    "imported_agents_crewai": "confused-deputy",
    "imported_agents_autogen": "confused-deputy",
    "imported_agents_pydantic_ai": "confused-deputy",
    # Cycles through agents that have tools (Phase 7, D38): an OpenAI Agents handoff loop, the
    # same across two files, a LangGraph supervisor with two tool-using workers, and two LangGraph
    # peers with different tools.
    "handoff_loop_with_tools.py": "cyclic-delegation",
    "handoff_loop_with_tools_cross_file": "cyclic-delegation",
    "langgraph_supervisor_workers.py": "cyclic-delegation",
    "langgraph_command_peers.py": "cyclic-delegation",  # peers with different tools, Command goto
    # Agent lists changed after construction (Phase 8a): a shell worker appended to an ADK
    # coordinator's tools (AgentTool) and sub_agents; a shell tool appended to an OpenAI agent.
    "adk_tools_append.py": "confused-deputy",
    "openai_agents_tools_append.py": "confused-deputy",
    # Pydantic AI delegation missed by 1.7.0 (Phase 8a): an agent run in a two-hop local helper,
    # and one run through its full module path (`research.workers.worker.run_sync`).
    "pydantic_ai_helper_delegation.py": "confused-deputy",
    "pydantic_ai_dotted_delegation": "confused-deputy",
    # Phase 8a: same-named nested node actions resolved by scope (D39); a rebound imported agent
    # whose own handoff is the import.
    "nested_same_name_actions.py": "confused-deputy",
    "rebound_imported_agent": "confused-deputy",
    # D39 follow-ups: a tool a factory returns, held in a variable; a Pydantic AI tool
    # registered on an imported agent before the name is rebound to a local one.
    "tool_from_factory.py": "confused-deputy",
    "pydantic_ai_rebound_agent": "confused-deputy",
    # Phase 8a: a langgraph-swarm handoff loop between agents with different tools (D40); a builder
    # compiled with a pause in its own file and without one in another (D34 across files).
    "langgraph_swarm_handoff_loop.py": "cyclic-delegation",
    "langgraph_cross_file_compile": "confused-deputy",
    # Phase 8b: a swarm pair sharing a tool, which D38 alone drops (D41); a path reachable only
    # through a list path map.
    "langgraph_swarm_shared_tool_loop.py": "cyclic-delegation",
    "langgraph_conditional_list.py": "confused-deputy",
    # Phase 8b: `function_tool(fn)` called as a function; a tool given as a method of a receiver
    # built from a module class, next to a harmless same-named function (D39).
    "openai_agents_function_tool_call.py": "confused-deputy",
    "adk_receiver_method_tool.py": "confused-deputy",
}

SAFE = [
    "human_approval_langgraph.py",
    "validated_langgraph.py",
    "readonly_mcp.json",
    "react_agent_langgraph.py",
    "interrupt_before_langgraph.py",
    "cross_file_app_validated",
    "pydantic_ai_approval.py",
    "autogen_approval.py",
    "google_adk_confirmation.py",
    "mcp_typescript_validated_app",
    "langgraph_js_approved_agent",  # middleware approval, enum schema, host allowlist (D18-D20)
    "ai_sdk_approved_route",  # toolApproval, enum schema, host allowlist (D18-D20)
    "openai_agents_js_approved",  # needsApproval: true, enum schema (D19, D20)
    "anthropic_tool_runner_allowlist.py",  # allowlist guard in a @beta_tool (D15, D28)
    "sdk_runner_ts_validated",  # runTools: host allowlist, zodFunction enum (D18, D20, D28)
    "raw_loop_input_approval.py",  # input() confirmation before every dispatch (D30)
    "langgraph_two_graphs.py",  # two unrelated graphs in one file: no lethal trifecta (D33)
    "langgraph_subgraph_approved.py",  # interrupt_before on the subgraph's own builder (D34)
    "imported_agents_shared_tool",  # both agents use one approval-gated tools.py tool (D35, D19)
    "react_executor_langgraph.py",  # ReAct loops (ToolNode, own executor) reaching a sink (D38)
    "adk_tools_append_approved.py",  # appended FunctionTool(require_confirmation=True) (D10)
    "openai_agents_tools_append_approved.py",  # extended needs_approval=True tool (D22)
    "pydantic_ai_helper_delegation_approved.py",  # helper delegation, requires_approval (D10)
    "nested_same_name_safe.py",  # a dangerous nested `step` that is never a node (D39)
    "langgraph_swarm_no_sink.py",  # a swarm loop with no sink; no FILE_WRITE handoff tool (D40)
    "langgraph_cross_file_compile_paused",  # both files' compiles pause before the shell (D34)
    "langgraphjs_generic_human_node.ts",  # interrupt() in a generic action, `humanNode<S, U>`
    "openai_agents_decorator_alias_approved.py",  # `@ft(needs_approval=True)`, an alias (D22)
]


pytestmark = pytest.mark.skipif(not typescript.available(), reason="needs the ts extra")


@pytest.mark.parametrize("filename,rule", VULNERABLE.items())
def test_vulnerable_fixture_flags_its_rule(filename, rule):
    result = scan_path(_FIXTURES / "vulnerable" / filename)
    rules_found = [f.rule_id for f in result.findings]
    assert rule in rules_found, f"{filename}: expected {rule}, got {rules_found}"


@pytest.mark.parametrize("filename", SAFE)
def test_safe_fixture_has_no_findings(filename):
    result = scan_path(_FIXTURES / "safe" / filename)
    detail = [(f.rule_id, f.severity.value, f.path or f.nodes_involved) for f in result.findings]
    assert result.findings == [], f"{filename}: expected no findings, got {detail}"


def _fixture_names(subdir: str) -> set[str]:
    """Fixture files, plus fixture directories (multi-file apps scanned as a whole)."""
    return {
        p.name for p in (_FIXTURES / subdir).iterdir()
        if p.suffix in {".py", ".json", ".ts"}
        or (p.is_dir() and not p.name.startswith((".", "__")))
    }


def test_all_fixture_files_are_covered():
    # Guard against adding a fixture file that no test references.
    assert _fixture_names("vulnerable") == set(VULNERABLE)
    assert _fixture_names("safe") == set(SAFE)
