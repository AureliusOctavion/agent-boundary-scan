"""OpenAI Agents JS extraction (roadmap Phase 4c; decisions D19-D21, D23, D25-D27).

Expected behavior comes from the SDK's own semantics (@openai/agents 0.23.1 read, not executed):
`tool()` validates a zod `parameters` before `execute` and only `JSON.parse`s a JSON-schema object
(`getSchemaAndParserFromInputType`); agent input guardrails run on the first agent's user input and
output guardrails on the final answer (`agent.ts`, `run.ts`); a SandboxAgent without
`capabilities` gets `[filesystem(), shell(), compaction()]` (`Capabilities.default`).
"""

from pathlib import Path

import pytest

from agent_boundary_scan.config import Config
from agent_boundary_scan.extraction import typescript
from agent_boundary_scan.graph.builder import build_graph
from agent_boundary_scan.graph.classify import classify_node
from agent_boundary_scan.ir import Capability, EdgeKind, NodeKind, SourceCategory
from agent_boundary_scan.pipeline import scan_path
from agent_boundary_scan.rules.boundaries import detect_boundaries

pytestmark = pytest.mark.skipif(not typescript.available(), reason="needs the ts extra")

_HEAD = ('import { Agent, RealtimeAgent, tool, handoff, webSearchTool, codeInterpreterTool,\n'
         '  shellTool, applyPatchTool, computerTool, hostedMcpTool, fileSearchTool }'
         ' from "@openai/agents";\n'
         'import { execSync } from "node:child_process";\nimport { z } from "zod";\n')
_RUN = ('const run = tool({ name: "run", description: "d",\n'
        '  parameters: z.object({ c: z.string() }), execute: async ({ c }) => execSync(c) });\n')
_FETCH = ('const fetchIt = tool({ name: "fetch_page", description: "d",\n'
          '  parameters: z.object({ u: z.string() }),\n'
          '  execute: async ({ u }) => (await fetch(u)).text() });\n')


def _extract(tmp_path: Path, body: str, name: str = "agent.ts", **others: str):
    for rel, source in {name: body, **{k.replace("__", "/"): v for k, v in others.items()}}.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    files = [f for f in tmp_path.rglob("*") if f.is_file()]
    return typescript.parse_javascript_source(tmp_path / name, typescript.JsProject(files))


def _nodes(result):
    return {n.id: n for n in result.nodes}


def _edges(result, kind):
    return sorted((e.source, e.target) for e in result.edges if e.kind is kind)


def _kinds(result):
    return sorted(u.kind for u in result.unresolved)


def _boundaries(result):
    return set(detect_boundaries(build_graph(result), Config()))


def _tainted_exec(node):
    return any(c.qualified_name == "child_process.execSync" and c.tainted
               for c in node.detected_calls)


def _rules(tmp_path, body):
    (tmp_path / "agent.ts").write_text(body, encoding="utf-8")
    return {(f.rule_id, f.sink_id) for f in scan_path(tmp_path).findings}


# --------------------------------------------------------------------------- agents and tools


@pytest.mark.parametrize("make", [
    'new Agent({ name: "Ops", tools: [run, fetchIt] })',
    'Agent.create({ name: "Ops", tools: [run, fetchIt] })',
    'new RealtimeAgent({ name: "Ops", tools: [run, fetchIt] })',
])
def test_an_agent_delegates_to_its_tools(tmp_path, make):
    result = _extract(tmp_path, _HEAD + _RUN + _FETCH + f"export const ops = {make};\n")
    nodes = _nodes(result)
    assert nodes["ops"].kind is NodeKind.AGENT and nodes["ops"].name == "Ops"
    assert _edges(result, EdgeKind.DELEGATION) == [("ops", "fetch_page"), ("ops", "run")]
    assert _tainted_exec(nodes["run"]) and result.unresolved == []


def test_a_namespace_import_and_the_realtime_entry_point(tmp_path):
    source = ('import * as agents from "@openai/agents";\n'
              'import { RealtimeAgent } from "@openai/agents/realtime";\n'
              'import { execSync } from "node:child_process";\nimport { z } from "zod";\n'
              'const run = agents.tool({ name: "run", description: "d",\n'
              '  parameters: z.object({ c: z.string() }),\n'
              '  execute: async ({ c }) => execSync(c) });\n'
              'const a = new agents.Agent({ name: "A", tools: [run] });\n'
              'const v = new RealtimeAgent({ name: "V", tools: [run] });\n')
    result = _extract(tmp_path, source)
    assert _edges(result, EdgeKind.DELEGATION) == [("a", "run"), ("v", "run")]


def test_an_agent_without_a_variable_is_named_by_class_and_line(tmp_path):
    source = _HEAD + _RUN + "run_agent(new Agent({ name: 'x', tools: [run] }));\n"
    line = source.count("\n")  # the last line
    node = _nodes(_extract(tmp_path, source))[f"Agent@{line}"]
    assert node.name == "x" and not node.name_is_locator


def test_another_frameworks_agent_is_not_read(tmp_path):
    source = ('import { Agent, tool } from "@mastra/core";\nimport "@openai/agents";\n'
              'const a = new Agent({ name: "A", tools: [tool({ execute: () => 1 })] });\n')
    assert _extract(tmp_path, source).nodes == []


def test_a_tool_without_a_name_takes_its_variable(tmp_path):
    source = _HEAD + ("const runIt = tool({ description: 'd',\n"
                      "  parameters: z.object({ c: z.string() }),"
                      " execute: async ({ c }) => execSync(c) });\n"
                      "const a = new Agent({ name: 'A', tools: [runIt] });\n")
    assert "runIt" in _nodes(_extract(tmp_path, source))


def test_a_tool_list_through_constants_spreads_and_imports(tmp_path):
    shared = _HEAD + _RUN + "export const base = [run];\n"
    source = _HEAD + _FETCH + ('import { base } from "./shared";\n'
                               "const all = [...base, fetchIt];\n"
                               "const a = new Agent({ name: 'A', tools: all });\n")
    result = _extract(tmp_path, source, **{"shared.ts": shared})
    assert _edges(result, EdgeKind.DELEGATION) == [("a", "fetch_page"), ("a", "run")]


def test_a_tool_list_from_a_local_factory(tmp_path):  # D23
    source = _HEAD + _RUN + _FETCH + ("function getTools() { return [run, fetchIt]; }\n"
                                      "const a = new Agent({ name: 'A', tools: getTools() });\n")
    assert _edges(_extract(tmp_path, source), EdgeKind.DELEGATION) == [
        ("a", "fetch_page"), ("a", "run")]


@pytest.mark.parametrize("tools", ["await mcp.listTools()", "[...extra, run]"])
def test_a_tool_list_that_cannot_be_read_is_reported(tmp_path, tools):
    source = _HEAD + _RUN + f"const a = new Agent({{ name: 'A', tools: {tools} }});\n"
    assert "dynamic_tool_list" in _kinds(_extract(tmp_path, source))


def test_agent_options_that_cannot_be_read_are_reported(tmp_path):
    source = _HEAD + "const a = new Agent(makeOptions());\nconst b = new Agent({ ...base });\n"
    result = _extract(tmp_path, source)
    assert _kinds(result) == ["dynamic_tool_list", "dynamic_tool_list"]
    assert {"a", "b"} <= set(_nodes(result))


def test_a_tool_from_another_package_is_named_without_a_body(tmp_path):
    source = _HEAD + ('import { searchTool } from "@acme/tools";\n'
                      "const a = new Agent({ name: 'A', tools: [searchTool, makeIt({})] });\n"
                      'import { makeIt } from "@acme/tools";\n')
    result = _extract(tmp_path, source)
    assert {"searchTool", "makeIt"} <= set(_nodes(result))
    assert result.unresolved == []


def test_a_tool_without_execute_is_reported(tmp_path):
    source = _HEAD + ("const t = tool({ name: 't', description: 'd', parameters: z.object({}) });\n"
                      "const a = new Agent({ name: 'A', tools: [t] });\n")
    assert "unresolved_handler" in _kinds(_extract(tmp_path, source))


# --------------------------------------------------------------------------- schema credit (D20)


def test_a_zod_enum_parameter_is_an_allowlist(tmp_path):
    source = _HEAD + ("const deploy = tool({ name: 'deploy', description: 'd',\n"
                      "  parameters: z.object({ env: z.enum(['dev', 'prod']) }),\n"
                      "  execute: async ({ env }) => execSync(`deploy ${env}`) });\n"
                      "const a = new Agent({ name: 'A', tools: [deploy] });\n")
    assert "deploy" in _boundaries(_extract(tmp_path, source))


def test_a_json_schema_object_gets_no_credit(tmp_path):
    # Only JSON.parse runs on a JSON-schema object: an enum in it is not enforced by the SDK.
    source = _HEAD + ("const deploy = tool({ name: 'deploy', description: 'd', strict: false,\n"
                      "  parameters: { type: 'object', properties: { env: { enum: ['dev'] } } },\n"
                      "  execute: async ({ env }) => execSync(`deploy ${env}`) });\n"
                      "const a = new Agent({ name: 'A', tools: [deploy] });\n")
    assert "deploy" not in _boundaries(_extract(tmp_path, source))


# --------------------------------------------------------------------------- handoffs and asTool


def test_handoffs_are_calls(tmp_path):
    source = _HEAD + ("const billing = new Agent({ name: 'Billing' });\n"
                      "const refunds = new Agent({ name: 'Refunds' });\n"
                      "const triage = new Agent({ name: 'Triage',\n"
                      "  handoffs: [billing, handoff(refunds, { toolNameOverride: 'r' })] });\n")
    assert _edges(_extract(tmp_path, source), EdgeKind.CALL) == [
        ("triage", "billing"), ("triage", "refunds")]


@pytest.mark.parametrize("update", [
    "billing.handoffs = [triage];\n",
    "billing.handoffs.push(triage);\n",
])
def test_handoffs_set_after_construction_close_the_cycle(tmp_path, update):
    source = _HEAD + ("const billing = new Agent({ name: 'Billing' });\n"
                      "const triage = new Agent({ name: 'Triage', handoffs: [billing] });\n"
                      + update)
    assert _edges(_extract(tmp_path, source), EdgeKind.CALL) == [
        ("billing", "triage"), ("triage", "billing")]


def test_a_handoff_to_an_agent_in_another_file_is_followed(tmp_path):
    other = _HEAD + _RUN + "export const ops = new Agent({ name: 'Ops', tools: [run] });\n"
    source = _HEAD + ('import { ops } from "./ops";\n'
                      "const triage = new Agent({ name: 'Triage', handoffs: [ops] });\n")
    result = _extract(tmp_path, source, **{"ops.ts": other})
    assert _edges(result, EdgeKind.CALL) == [("triage", "ops")]
    assert _edges(result, EdgeKind.DELEGATION) == [("ops", "run")]
    assert _nodes(result)["ops"].provenance.file.endswith("ops.ts")


def test_an_unreadable_handoff_is_reported(tmp_path):
    source = _HEAD + "const t = new Agent({ name: 'T', handoffs: [pick(), ...more] });\n"
    assert _kinds(_extract(tmp_path, source)) == ["dynamic_handoff", "dynamic_handoffs"]


def test_as_tool_makes_the_sub_agents_tools_reachable(tmp_path):  # D27
    source = _HEAD + _RUN + _FETCH + (
        "const worker = new Agent({ name: 'Worker', tools: [run] });\n"
        "const boss = new Agent({ name: 'Boss', tools: [fetchIt,\n"
        "  worker.asTool({ toolName: 'ask_worker', toolDescription: 'd' }),\n"
        "  worker.asTool({ toolDescription: 'again' })] });\n")
    result = _extract(tmp_path, source)
    assert _edges(result, EdgeKind.DELEGATION) == [
        ("ask_worker", "worker"), ("boss", "ask_worker"), ("boss", "fetch_page"),
        ("boss", "worker.asTool"), ("worker", "run"), ("worker.asTool", "worker")]
    assert ("confused-deputy", "run") in _rules(tmp_path, source)


def test_as_tool_on_something_not_an_agent_is_reported(tmp_path):
    source = _HEAD + "const a = new Agent({ name: 'A', tools: [mystery.asTool({})] });\n"
    assert _kinds(_extract(tmp_path, source)) == ["dynamic_tool_ref"]


# --------------------------------------------------------------------------- approvals (D19)


@pytest.mark.parametrize("setting,approved,gap", [
    ("needsApproval: true", True, False),
    ("needsApproval: false", False, False),
    ("needsApproval: async (_ctx, { c }) => c.includes('rm')", False, True),
    ("", False, False),
])
def test_needs_approval_on_a_tool(tmp_path, setting, approved, gap):
    comma = ", " if setting else ""
    source = _HEAD + (f"const run = tool({{ name: 'run', description: 'd'{comma}{setting},\n"
                      "  parameters: z.object({ c: z.string() }), "
                      "execute: async ({ c }) => execSync(c) });\n"
                      "const a = new Agent({ name: 'A', tools: [run] });\n")
    result = _extract(tmp_path, source)
    assert _nodes(result)["run"].is_interrupt_point is approved
    assert ("conditional_approval" in _kinds(result)) is gap


@pytest.mark.parametrize("make", [
    "shellTool({ shell, needsApproval: true })",
    "applyPatchTool({ editor, needsApproval: true })",
    "computerTool({ computer, needsApproval: true })",
    "worker.asTool({ toolName: 'w', needsApproval: true })",
])
def test_needs_approval_on_built_in_tools_and_as_tool(tmp_path, make):
    source = _HEAD + ("const worker = new Agent({ name: 'Worker' });\n"
                      f"const a = new Agent({{ name: 'A', tools: [{make}] }});\n")
    result = _extract(tmp_path, source)
    tools = [n for n in result.nodes if n.kind is NodeKind.TOOL]
    assert len(tools) == 1 and tools[0].is_interrupt_point


# --------------------------------------------------------------------------- built-in tools (D25)


@pytest.mark.parametrize("make,capability,source", [
    ("webSearchTool()", None, SourceCategory.UNTRUSTED_EXTERNAL),
    ("fileSearchTool(['vs_1'])", None, SourceCategory.UNTRUSTED_EXTERNAL),
    ("codeInterpreterTool()", Capability.CODE_EXEC, None),
    ("shellTool({ shell })", Capability.CODE_EXEC, None),
    ("applyPatchTool({ editor })", Capability.FILE_WRITE, None),
    ("computerTool({ computer })", Capability.CODE_EXEC, SourceCategory.UNTRUSTED_EXTERNAL),
])
def test_built_in_tools_are_classified_by_class(tmp_path, make, capability, source):
    result = _extract(tmp_path, _HEAD + f"const a = new Agent({{ name: 'A', tools: [{make}] }});\n")
    tool = classify_node(next(n for n in result.nodes if n.kind is NodeKind.TOOL))
    assert any(e.startswith("tool-class:") for e in tool.classification_evidence)
    if capability is not None:
        assert capability in tool.capabilities
    assert Capability.NETWORK_EGRESS not in tool.capabilities
    assert tool.source_category is (source or SourceCategory.TRUSTED_INTERNAL)


def test_hosted_search_feeding_a_shell_is_a_confused_deputy(tmp_path):
    source = _HEAD + ("const a = new Agent({ name: 'A',\n"
                      "  tools: [webSearchTool(), shellTool({ shell })] });\n")
    assert ("confused-deputy", "shellTool") in _rules(tmp_path, source)


@pytest.mark.parametrize("option", [
    "mcpServers: [server]",
    "tools: [hostedMcpTool({ serverLabel: 'gh', serverUrl: 'https://x' })]",
])
def test_mcp_tools_are_external_toolsets(tmp_path, option):
    result = _extract(tmp_path, _HEAD + f"const a = new Agent({{ name: 'A', {option} }});\n")
    assert _kinds(result) == ["external_toolset"]
    assert [n.kind for n in result.nodes] == [NodeKind.AGENT]


@pytest.mark.parametrize("capabilities,expected", [
    ("capabilities: [shell(), filesystem(), memory()]", {"sandboxShell", "sandboxFilesystem"}),
    ("capabilities: [shell()]", {"sandboxShell"}),
    ("capabilities: Capabilities.default()", {"sandboxShell", "sandboxFilesystem"}),
    ("capabilities: [...Capabilities.default(), memory()]", {"sandboxShell", "sandboxFilesystem"}),
    ("", {"sandboxShell", "sandboxFilesystem"}),  # the SDK's default set
])
def test_sandbox_capabilities_are_tools(tmp_path, capabilities, expected):
    source = ('import { SandboxAgent, shell, filesystem, memory, Capabilities }'
              ' from "@openai/agents/sandbox";\n'
              f"const box = new SandboxAgent({{ name: 'Box', {capabilities} }});\n")
    result = _extract(tmp_path, source)
    assert {t for _, t in _edges(result, EdgeKind.DELEGATION)} == expected
    assert result.unresolved == []
    shell = classify_node(_nodes(result)["sandboxShell"])
    assert "tool-class:sandboxShell -> CODE_EXEC" in shell.classification_evidence


# --------------------------------------------------------------------------- guardrails (D26)


def test_a_tool_guardrail_is_a_boundary(tmp_path):
    source = _HEAD + _FETCH + (
        "const run = tool({ name: 'run', description: 'd', inputGuardrails: [noRm],\n"
        "  parameters: z.object({ c: z.string() }), execute: async ({ c }) => execSync(c) });\n"
        "const a = new Agent({ name: 'A', tools: [fetchIt, run] });\n")
    result = _extract(tmp_path, source)
    assert _nodes(result)["run"].has_sdk_guardrail and "run" in _boundaries(result)
    assert ("confused-deputy", "run") not in _rules(tmp_path, source)


def test_an_agent_guardrail_is_not_a_boundary(tmp_path):
    source = _HEAD + _RUN + _FETCH + (
        "const a = new Agent({ name: 'A', tools: [fetchIt, run],\n"
        "  inputGuardrails: [check], outputGuardrails: [check] });\n")
    result = _extract(tmp_path, source)
    assert not any(n.has_sdk_guardrail for n in result.nodes)
    assert ("confused-deputy", "run") in _rules(tmp_path, source)


def test_a_raw_zod_shape_gets_no_credit(tmp_path):
    # `{ env: z.enum(...) }` is not a zod object: the SDK treats it as a JSON schema (JSON.parse
    # only), so the enum is never checked.
    source = _HEAD + ("const deploy = tool({ name: 'deploy', description: 'd',\n"
                      "  parameters: { env: z.enum(['dev', 'prod']) },\n"
                      "  execute: async ({ env }) => execSync(`deploy ${env}`) });\n"
                      "const a = new Agent({ name: 'A', tools: [deploy] });\n")
    assert "deploy" not in _boundaries(_extract(tmp_path, source))


def test_a_built_in_tool_in_a_variable_keeps_its_class(tmp_path):
    source = _HEAD + ("const search = webSearchTool({ searchContextSize: 'low' });\n"
                      "const a = new Agent({ name: 'A', tools: [search] });\n")
    assert _nodes(_extract(tmp_path, source))["webSearchTool"].name == "webSearchTool"


def test_a_tool_factory_with_several_returns_is_reported(tmp_path):  # D23
    source = _HEAD + _RUN + _FETCH + (
        "function pick(safe) { if (safe) return fetchIt; return run; }\n"
        "const a = new Agent({ name: 'A', tools: [pick(true)] });\n")
    result = _extract(tmp_path, source)
    assert _edges(result, EdgeKind.DELEGATION) == [] and _kinds(result) == ["dynamic_tool_ref"]
