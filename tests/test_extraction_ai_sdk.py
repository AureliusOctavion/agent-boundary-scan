"""Vercel AI SDK extraction (roadmap Phase 4b, decisions D19, D20, D21).

Expected behavior comes from the SDK's own semantics (ai 7.1.1 read, not executed): tool input is
validated against `inputSchema` before `execute` (`doParseToolCall`), and `resolveToolApproval`
lets a call's `toolApproval` (a function, or the tool's entry) take precedence over the tool's own
`needsApproval`.
"""

from pathlib import Path

import pytest

from agent_boundary_scan.config import Config
from agent_boundary_scan.extraction import typescript
from agent_boundary_scan.graph.builder import build_graph
from agent_boundary_scan.graph.classify import classify_node
from agent_boundary_scan.ir import Capability, EdgeKind, NodeKind
from agent_boundary_scan.pipeline import scan_path
from agent_boundary_scan.rules.boundaries import detect_boundaries

pytestmark = pytest.mark.skipif(not typescript.available(), reason="needs the ts extra")

_HEAD = ('import { generateText, streamText, tool, dynamicTool, ToolLoopAgent, Experimental_Agent }'
         ' from "ai";\n'
         'import { execSync } from "node:child_process";\nimport { z } from "zod";\n')
_RUN = ("const run = tool({ inputSchema: z.object({ c: z.string() }), "
        "execute: async ({ c }) => execSync(c) });\n")
_FETCH = ("const fetchIt = tool({ inputSchema: z.object({ u: z.string() }), "
          "execute: async ({ u }) => (await fetch(u)).text() });\n")


def _extract(tmp_path: Path, body: str, name: str = "route.ts", **others: str):
    for rel, source in {name: body, **{k.replace("__", "/"): v for k, v in others.items()}}.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    files = [f for f in tmp_path.rglob("*") if f.is_file()]
    return typescript.parse_javascript_source(tmp_path / name, typescript.JsProject(files))


def _nodes(result):
    return {n.id: n for n in result.nodes}


def _delegations(result):
    return sorted((e.source, e.target) for e in result.edges if e.kind is EdgeKind.DELEGATION)


def _kinds(result):
    return sorted(u.kind for u in result.unresolved)


def _boundaries(result):
    return set(detect_boundaries(build_graph(result), Config()))


def _tainted_exec(node):
    return any(c.qualified_name == "child_process.execSync" and c.tainted
               for c in node.detected_calls)


# --------------------------------------------------------------------------- agents (D21)


@pytest.mark.parametrize("agent,expected", [
    ("export async function POST(req) {\n  return streamText({ model, tools: { run } });\n}\n",
     "POST"),
    ("export const POST = async (req) => generateText({ model, tools: { run } });\n", "POST"),
    ("class Chat { async reply() { return generateText({ model, tools: { run } }); } }\n",
     "reply"),
    # an anonymous callback takes the named function around it
    ("function serve() { app.post('/chat', async () => streamText({ model, tools: { run } })); }\n",
     "serve"),
    ("await generateText({ model, tools: { run } });\n", "generateText@5"),
    ("export const helper = new ToolLoopAgent({ model, tools: { run } });\n", "helper"),
    ("export const helper = new Experimental_Agent({ model, tools: { run } });\n", "helper"),
    ("register(new ToolLoopAgent({ model, tools: { run } }));\n", "ToolLoopAgent@5"),
])
def test_agents_are_named_and_delegate_to_their_tools(tmp_path, agent, expected):
    result = _extract(tmp_path, _HEAD + _RUN + agent)
    assert _delegations(result) == [(expected, "run")]
    assert _nodes(result)[expected].kind is NodeKind.AGENT


def test_two_agents_in_one_function_stay_separate(tmp_path):
    source = _HEAD + _RUN + _FETCH + (
        "export async function POST() {\n"
        "  await generateText({ model, tools: { run } });\n"
        "  return streamText({ model, tools: { fetchIt } });\n}\n")
    assert _delegations(_extract(tmp_path, source)) == [("POST", "run"), ("POST@8", "fetchIt")]


def test_a_call_site_name_is_not_read_for_capabilities(tmp_path):
    source = _HEAD + _RUN + (
        "export async function POST() { return streamText({ model, tools: { run } }); }\n"
        "export const emailSender = new ToolLoopAgent({ model, tools: { run } });\n")
    nodes = _nodes(_extract(tmp_path, source))
    post, sender = classify_node(nodes["POST"]), classify_node(nodes["emailSender"])
    assert nodes["POST"].name_is_locator and not nodes["emailSender"].name_is_locator
    assert post.capabilities == [Capability.READ_ONLY_QUERY]  # "post" read as egress before
    assert Capability.NETWORK_EGRESS in sender.capabilities  # a chosen name still counts


def test_a_call_without_tools_is_not_an_agent(tmp_path):
    source = _HEAD + "await generateText({ model, prompt: 'hi' });\n"
    result = _extract(tmp_path, source)
    assert result.nodes == [] and result.unresolved == []


@pytest.mark.parametrize("call,kind", [
    ("await generateText(options);\n", "dynamic_tool_list"),
    ("await generateText({ ...options, model });\n", "dynamic_tool_list"),
    ("await generateText({ model, tools: await mcp.tools() });\n", "dynamic_tool_list"),
    ("await generateText({ model, tools: { run: makeTool() } });\nfunction makeTool() {}\n",
     "dynamic_tool_ref"),
])
def test_what_cannot_be_read_is_reported(tmp_path, call, kind):
    assert kind in _kinds(_extract(tmp_path, _HEAD + call))


def test_a_file_that_only_mentions_ai_is_not_claimed(tmp_path):
    source = 'const provider = "ai";\nfunction broken( {\n'  # a syntax error, no AI SDK import
    assert _kinds(_extract(tmp_path, source)) == []


def test_generate_text_from_another_package_is_not_read(tmp_path):
    source = ('import { generateText } from "./llm";\nimport { tool } from "ai";\n'
              "await generateText({ model, tools: { run: tool({ execute: async () => 1 }) } });\n")
    assert _extract(tmp_path, source).nodes == []


# --------------------------------------------------------------------------- tools


def test_tool_lists_follow_constants_spreads_and_imports(tmp_path):
    shared = _HEAD + _RUN + "export const base = { run };\n"
    source = _HEAD + _FETCH + ('import { base } from "./shared";\n'
                               "const tools = { ...base, fetchIt };\n"
                               "await generateText({ model, tools });\n")
    result = _extract(tmp_path, source, **{"shared.ts": shared})
    assert {t for _, t in _delegations(result)} == {"run", "fetchIt"}
    assert _tainted_exec(_nodes(result)["run"])


@pytest.mark.parametrize("definition", [
    "tool({ inputSchema: z.object({ c: z.string() }), execute: async ({ c }) => execSync(c) })",
    # v4 spelling
    "tool({ parameters: z.object({ c: z.string() }), execute: async ({ c }) => execSync(c) })",
    "dynamicTool({ inputSchema: z.object({ c: z.string() }), "
    "execute: async ({ c }) => execSync(c) })",
    # tool() is optional: a plain object is a tool too
    "{ inputSchema: z.object({ c: z.string() }), execute: async ({ c }) => execSync(c) }",
    # method shorthand
    "tool({ inputSchema: z.object({ c: z.string() }), "
    "async execute({ c }) { return execSync(c); } })",
    # execute names a function
    "tool({ inputSchema: z.object({ c: z.string() }), execute: runIt })",
])
def test_tool_definitions_are_scanned(tmp_path, definition):
    source = _HEAD + "async function runIt({ c }) { return execSync(c); }\n" + (
        f"await generateText({{ model, tools: {{ shell: {definition} }} }});\n")
    node = _nodes(_extract(tmp_path, source))["shell"]
    assert node.kind is NodeKind.TOOL and _tainted_exec(node)


def test_a_provider_tool_with_execute_is_scanned(tmp_path):
    source = _HEAD + 'import { anthropic } from "@ai-sdk/anthropic";\n' + (
        "await generateText({ model, tools: { bash: anthropic.tools.bash_20250124({\n"
        "  inputSchema: z.object({ command: z.enum(['ls']) }),\n"
        "  execute: async ({ command }) => execSync(command) }) } });\n")
    node = _nodes(_extract(tmp_path, source))["bash"]
    assert _tainted_exec(node)
    # the provider defines the schema; an inputSchema option is not what the SDK validates
    assert not node.has_allowlist_check


def test_a_tool_from_another_framework_is_not_read_as_an_ai_sdk_tool(tmp_path):
    source = _HEAD.replace("tool, dynamicTool", "dynamicTool") + (
        'import { tool } from "@langchain/core/tools";\n'
        "const lc = tool(async ({ c }) => execSync(c), "
        "{ name: 'lc', schema: z.object({ c: z.enum(['ls']) }) });\n"
        "await generateText({ model, tools: { lc } });\n")
    result = _extract(tmp_path, source)
    node = _nodes(result)["lc"]  # named, opaque: not an AI SDK definition
    assert node.detected_calls == [] and not node.has_allowlist_check
    assert not {"client_implemented_tool", "dynamic_tool_ref"} & set(_kinds(result))


@pytest.mark.parametrize("entry", [
    "web: openai.tools.webSearch({})",  # provider-executed
    "web: searchTool",  # imported from a package
    "web",  # the same, as a shorthand property
])
def test_tools_defined_elsewhere_are_named_without_a_body(tmp_path, entry):
    source = _HEAD + ('import { openai } from "@ai-sdk/openai";\n'
                      'import { searchTool, web } from "some-package";\n'
                      f"await generateText({{ model, tools: {{ {entry} }} }});\n")
    result = _extract(tmp_path, source)
    assert "dynamic_tool_ref" not in _kinds(result)
    node = _nodes(result)["web"]
    assert node.kind is NodeKind.TOOL and node.detected_calls == []
    assert "client_implemented_tool" not in _kinds(result)


def test_a_tool_without_execute_runs_in_the_client(tmp_path):
    source = _HEAD + ("await streamText({ model, tools: { askUser: "
                      "tool({ inputSchema: z.object({ q: z.string() }) }) } });\n")
    result = _extract(tmp_path, source)
    assert _nodes(result)["askUser"].detected_calls == []
    assert "client_implemented_tool" in _kinds(result)
    assert "unresolved_handler" not in _kinds(result)


def test_one_name_for_two_different_tools_keeps_both(tmp_path):
    source = _HEAD + _RUN + _FETCH + (
        "async function a() { return generateText({ model, tools: { act: run } }); }\n"
        "async function b() { return generateText({ model, tools: { act: fetchIt } }); }\n")
    result = _extract(tmp_path, source)
    assert _delegations(result) == [("a", "act"), ("b", "act@5")]
    assert _tainted_exec(_nodes(result)["act"]) and not _tainted_exec(_nodes(result)["act@5"])


def test_a_tool_shared_by_two_agents_is_one_node(tmp_path):
    source = _HEAD + _RUN + (
        "async function a() { return generateText({ model, tools: { run } }); }\n"
        "async function b() { return streamText({ model, tools: { run } }); }\n")
    result = _extract(tmp_path, source)
    assert [n.id for n in result.nodes if n.kind is NodeKind.TOOL] == ["run"]
    assert _delegations(result) == [("a", "run"), ("b", "run")]


def test_a_tool_that_runs_an_agent_delegates_to_it(tmp_path):
    source = _HEAD + _RUN + (
        "const research = tool({ inputSchema: z.object({ q: z.string() }),\n"
        "  execute: async ({ q }) => (await generateText({ model, prompt: q, tools: { run } }))"
        ".text });\n"
        "export async function POST() { return streamText({ model, tools: { research } }); }\n")
    result = _extract(tmp_path, source)
    inner = next(n.id for n in result.nodes if n.kind is NodeKind.AGENT and n.id != "POST")
    assert ("research", inner) in _delegations(result)
    assert (inner, "run") in _delegations(result)


# --------------------------------------------------------------------------- schemas (D20)


@pytest.mark.parametrize("key", ["inputSchema", "parameters"])
def test_an_allowlisted_schema_makes_the_tool_a_boundary(tmp_path, key):
    source = _HEAD + (
        f"const op = tool({{ {key}: z.object({{ c: z.enum(['ls', 'pwd']) }}), "
        "execute: async ({ c }) => execSync(c) });\n"
        "await generateText({ model, tools: { op } });\n")
    assert "op" in _boundaries(_extract(tmp_path, source))


@pytest.mark.parametrize("refine", [
    "experimental_refineToolInput: { op: async (i) => i }",
    "experimental_refineToolInput: refinements",  # not readable: every tool loses the credit
])
def test_refining_input_after_validation_voids_the_schema_credit(tmp_path, refine):
    source = _HEAD + (
        "const op = tool({ inputSchema: z.object({ c: z.enum(['ls', 'pwd']) }), "
        "execute: async ({ c }) => execSync(c) });\n"
        f"await generateText({{ model, tools: {{ op }}, {refine} }});\n")
    assert "op" not in _boundaries(_extract(tmp_path, source))


def test_refinement_of_another_tool_keeps_the_credit(tmp_path):
    source = _HEAD + _RUN + (
        "const op = tool({ inputSchema: z.object({ c: z.enum(['ls', 'pwd']) }), "
        "execute: async ({ c }) => execSync(c) });\n"
        "await generateText({ model, tools: { op, run }, "
        "experimental_refineToolInput: { run: async (i) => i } });\n")
    assert "op" in _boundaries(_extract(tmp_path, source))


# --------------------------------------------------------------------------- approvals (D19)


def _approval_case(tmp_path, needs: str | None, approval: str | None):
    option = f", needsApproval: {needs}" if needs else ""
    call_option = f", toolApproval: {approval}" if approval else ""
    source = _HEAD + (
        "const run = tool({ inputSchema: z.object({ c: z.string() }), "
        f"execute: async ({{ c }}) => execSync(c){option} }});\n"
        f"await generateText({{ model, tools: {{ run }}{call_option} }});\n")
    result = _extract(tmp_path, source)
    return _nodes(result)["run"].is_interrupt_point, "conditional_approval" in _kinds(result)


@pytest.mark.parametrize("needs,approval,approved,reported", [
    ("true", None, True, False),
    ("false", None, False, False),
    ("(input) => input.c.includes('rm')", None, False, True),
    (None, "{ run: 'user-approval' }", True, False),
    (None, "{ run: { type: 'user-approval', reason: 'shell' } }", True, False),
    (None, "{ run: 'approved' }", False, False),
    (None, "{ run: { type: 'approved', reason: 'safe' } }", False, False),
    (None, "{ run: { type: 'denied' } }", False, False),
    (None, "{ run: { ...base, type: 'user-approval' } }", False, True),
    (None, "{ run: 'not-applicable' }", False, False),
    (None, "{ run: (input) => 'user-approval' }", False, True),
    # the call's entry for the tool wins over the tool's own setting
    ("true", "{ run: 'approved' }", False, False),
    ("false", "{ run: 'user-approval' }", True, False),
    # an entry for another tool leaves the tool's own setting in force
    ("true", "{ other: 'approved' }", True, False),
    # a toolApproval function decides for every tool, needsApproval included
    ("true", "({ toolCall }) => 'user-approval'", False, True),
    ("true", "{ ...settings }", False, True),
    (None, "SETTINGS", False, True),
])
def test_approval_resolves_as_the_sdk_does(tmp_path, needs, approval, approved, reported):
    assert _approval_case(tmp_path, needs, approval) == (approved, reported)


def test_a_constant_approval_table_is_followed(tmp_path):
    source = _HEAD + _RUN + ("const APPROVAL = { run: 'user-approval' };\n"
                             "await generateText({ model, tools: { run }, "
                             "toolApproval: APPROVAL });\n")
    assert _nodes(_extract(tmp_path, source))["run"].is_interrupt_point


@pytest.mark.parametrize("second,approved", [
    ("toolApproval: { run: 'user-approval' }", True),
    ("toolApproval: { run: 'approved' }", False),
    ("", False),
])
def test_a_shared_tool_is_approved_only_if_every_agent_approves_it(tmp_path, second, approved):
    source = _HEAD + _RUN + (
        "async function a() { return generateText({ model, tools: { run }, "
        "toolApproval: { run: 'user-approval' } }); }\n"
        f"async function b() {{ return generateText({{ model, tools: {{ run }}, {second} }}); }}\n")
    assert _nodes(_extract(tmp_path, source))["run"].is_interrupt_point is approved


def test_tool_level_approval_counts_for_every_agent_that_keeps_it(tmp_path):
    source = _HEAD + (
        "const run = tool({ inputSchema: z.object({ c: z.string() }), "
        "execute: async ({ c }) => execSync(c), needsApproval: true });\n"
        "async function a() { return generateText({ model, tools: { run } }); }\n"
        "async function b() { return streamText({ model, tools: { run } }); }\n")
    assert _nodes(_extract(tmp_path, source))["run"].is_interrupt_point


# --------------------------------------------------------------------------- end to end


def test_untrusted_page_reaching_a_shell_tool_is_a_confused_deputy(tmp_path):
    (tmp_path / "route.ts").write_text(_HEAD + _RUN + _FETCH + (
        "export async function POST() {\n"
        "  return streamText({ model, tools: { fetchIt, run } });\n}\n"), encoding="utf-8")
    findings = scan_path(tmp_path).findings
    deputy = [f for f in findings if f.rule_id == "confused-deputy"]
    assert [(f.source_id, f.sink_id) for f in deputy] == [("fetchIt", "run")]
    assert not any(f.sink_id == "POST" for f in findings)


def test_shares_a_file_with_langgraph_without_clashing(tmp_path):
    source = _HEAD + 'import { createReactAgent } from "@langchain/langgraph/prebuilt";\n' + (
        _RUN + 'import { tool as lcTool } from "@langchain/core/tools";\n'
        "const lcRun = lcTool(async ({ c }) => execSync(c), { name: 'run', "
        "schema: z.object({ c: z.string() }) });\n"
        "createReactAgent({ llm, tools: [lcRun] });\n"
        "await generateText({ model, tools: { run } });\n")
    result = _extract(tmp_path, source)
    ids = [n.id for n in result.nodes]
    assert len(ids) == len(set(ids)) and "run" in ids and "run@5" in ids


# --------------------------------------------------------------------------- local factories (D23)

_SHELL_TOOL = ("tool({ inputSchema: z.object({ c: z.string() }), "
               "execute: async ({ c }) => execSync(c) })")


@pytest.mark.parametrize("factory,use", [
    (f"const makeShell = (opts) => {_SHELL_TOOL};\n", "makeShell({ session })"),
    (f"function makeShell(opts) {{ const t = {_SHELL_TOOL}; return t; }}\n", "makeShell({})"),
    # a factory returning another factory's tool
    (f"const inner = () => {_SHELL_TOOL};\nconst makeShell = () => inner();\n", "makeShell()"),
    # a return inside a nested callback is not the factory's
    (f"function makeShell() {{ const f = () => {{ return 1; }}; return {_SHELL_TOOL}; }}\n",
     "makeShell()"),
])
def test_a_tool_built_by_a_local_factory_is_read(tmp_path, factory, use):
    source = _HEAD + factory + f"await generateText({{ model, tools: {{ shell: {use} }} }});\n"
    result = _extract(tmp_path, source)
    assert _tainted_exec(_nodes(result)["shell"])
    assert "dynamic_tool_ref" not in _kinds(result)


def test_a_factory_in_another_file_is_followed(tmp_path):
    factory = _HEAD + (
        f"export function createShell({{ session }}) {{ return {_SHELL_TOOL}; }}\n")
    source = _HEAD + ('import { createShell } from "./tools/shell";\n'
                      "await generateText({ model, tools: "
                      "{ shell: createShell({ session }) } });\n")
    node = _nodes(_extract(tmp_path, source, **{"tools__shell.ts": factory}))["shell"]
    assert _tainted_exec(node) and node.provenance.file.endswith("shell.ts")


def test_a_factory_with_several_returns_is_reported(tmp_path):
    source = _HEAD + (f"function makeShell(x) {{ if (x) return {_SHELL_TOOL}; return other; }}\n"
                      "await generateText({ model, tools: { shell: makeShell(1) } });\n")
    result = _extract(tmp_path, source)
    assert "shell" not in _nodes(result)
    assert any(u.kind == "dynamic_tool_ref" and "2 possible return values" in u.detail
               for u in result.unresolved)


def test_factory_arguments_are_not_model_input(tmp_path):
    source = _HEAD + ("const makeRunner = (cmd) => tool({ inputSchema: z.object({}), "
                      "execute: async () => execSync(cmd) });\n"
                      "await generateText({ model, tools: { runner: makeRunner('ls') } });\n")
    node = _nodes(_extract(tmp_path, source))["runner"]
    calls = [c for c in node.detected_calls if c.qualified_name == "child_process.execSync"]
    assert calls and not any(c.tainted for c in calls)


@pytest.mark.parametrize("factory,use", [
    ("const buildTools = (ctx) => ({ run, fetchIt });\n", "buildTools(ctx)"),
    ("async function getTools() { return { run, fetchIt }; }\n", "await getTools()"),
    ("function getTools(all) { if (all) return { run, fetchIt }; return { run }; }\n",
     "getTools(true)"),
])
def test_a_tools_object_built_by_a_local_factory_is_read(tmp_path, factory, use):
    source = _HEAD + _RUN + _FETCH + factory + f"await generateText({{ model, tools: {use} }});\n"
    result = _extract(tmp_path, source)
    assert {t for _, t in _delegations(result)} == {"run", "fetchIt"}
    assert "dynamic_tool_list" not in _kinds(result)


# ---------------------------------------------------------------------- providers in code (D24)


def test_a_provider_created_in_code_is_still_a_provider(tmp_path):
    source = _HEAD + ('import { createAnthropic } from "@ai-sdk/anthropic";\n'
                      "const anthropic = createAnthropic({ apiKey });\n"
                      "await generateText({ model, tools: {\n"
                      "  bash: anthropic.tools.bash_20250124({\n"
                      "    execute: async ({ command }) => execSync(command) }),\n"
                      "  web: anthropic.tools.webSearch_20250305({ maxUses: 3 }) } });\n")
    result = _extract(tmp_path, source)
    nodes = _nodes(result)
    assert _tainted_exec(nodes["bash"]) and not nodes["bash"].has_allowlist_check
    assert nodes["web"].detected_calls == []
    assert "dynamic_tool_ref" not in _kinds(result)


def test_an_object_made_by_local_code_is_not_a_provider(tmp_path):
    source = _HEAD + ("function makeKit() { return { tools: {} }; }\n"
                      "const kit = makeKit();\n"
                      "await generateText({ model, tools: { web: kit.tools.search({}) } });\n")
    assert "dynamic_tool_ref" in _kinds(_extract(tmp_path, source))
