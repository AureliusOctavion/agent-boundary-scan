"""Anthropic and OpenAI TypeScript tool runners (roadmap Phase 5a; decisions D28, D29, D19-D21).

Expected behavior comes from the SDKs' own semantics (@anthropic-ai/sdk e737745 and openai-node
92a854a, read, not executed): `betaZodTool` sets `parse: inputSchema.parse` and the runner parses
before `run` (`helpers/beta/zod.ts`, `BetaRunnableTool.ts`); `betaTool` sets `parse` to a type cast
(`helpers/beta/json-schema.ts`); `zodFunction` parses with `parseZodObject` before `function`
(`helpers/zod.ts`, `AbstractChatCompletionRunner.ts`); a raw `runTools` function gets whatever its
`parse` does (`JSON.parse` in the SDK's examples).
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

_HEAD = ('import Anthropic from "@anthropic-ai/sdk";\n'
         'import { betaZodTool } from "@anthropic-ai/sdk/helpers/beta/zod";\n'
         'import { betaTool } from "@anthropic-ai/sdk/helpers/beta/json-schema";\n'
         'import { execSync } from "node:child_process";\nimport { z } from "zod";\n')
_OPENAI = ('import OpenAI from "openai";\nimport { zodFunction } from "openai/helpers/zod";\n'
           'import { execSync } from "node:child_process";\nimport { z } from "zod";\n')
_RUN = ('const run = betaZodTool({ name: "run", description: "d",\n'
        '  inputSchema: z.object({ c: z.string() }), run: async ({ c }) => execSync(c) });\n')


def _runner(tools, fn="main"):
    return (f"export async function {fn}() {{\n  const client = new Anthropic();\n"
            f"  return client.beta.messages.toolRunner({{ model: 'm', max_tokens: 1,\n"
            f"    messages: [], tools: {tools} }});\n}}\n")


def _run_tools(tools, fn="main"):
    return (f"export async function {fn}() {{\n  const client = new OpenAI();\n"
            f"  return client.chat.completions.runTools({{ model: 'm', messages: [],\n"
            f"    tools: {tools} }});\n}}\n")


def _extract(tmp_path: Path, body: str, name: str = "agent.ts", **others: str):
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


def _classified(result, node_id):
    node = _nodes(result)[node_id]
    classify_node(node)
    return node


# --------------------------------------------------------------------------- agents


def test_a_tool_runner_is_an_agent_named_by_its_function(tmp_path):
    result = _extract(tmp_path, _HEAD + _RUN + _runner("[run]"))
    agent = _nodes(result)["main"]
    assert agent.kind is NodeKind.AGENT and agent.name_is_locator
    assert agent.provenance.origin == "sdk_runner"
    assert _delegations(result) == [("main", "run")]
    assert _tainted_exec(_nodes(result)["run"])


def test_a_runner_outside_a_function_is_named_by_line(tmp_path):
    src = _HEAD + _RUN + ("const client = new Anthropic();\n"
                          "client.beta.sessions.events.toolRunner('s', { tools: [run] });\n")
    assert _delegations(_extract(tmp_path, src)) == [("toolRunner@9", "run")]


def test_a_runner_in_a_file_without_the_sdk_is_not_read(tmp_path):
    src = "export function main(c) { return c.beta.messages.toolRunner({ tools: [x] }); }\n"
    assert _extract(tmp_path, src).nodes == []


def test_a_file_that_only_imports_the_sdk_is_not_claimed(tmp_path):
    # No runner: an unresolved alias in it is not reported by this parser (any app calling a
    # model imports the SDK); a file with a runner is claimed and reports it.
    head = 'import Anthropic from "@anthropic-ai/sdk";\nimport { x } from "@/missing";\n'
    (tmp_path / "tsconfig.json").write_text('{"compilerOptions": {"paths": {"@/*": ["./*"]}}}')
    assert _kinds(_extract(tmp_path, head + "export const c = new Anthropic();\n")) == []
    with_runner = head + _runner("[x]")
    assert "unresolved_import" in _kinds(_extract(tmp_path, with_runner))


def test_runner_options_that_cannot_be_read_are_reported(tmp_path):
    src = _HEAD + "export function main(c, opts) { return c.beta.messages.toolRunner(opts); }\n"
    assert _kinds(_extract(tmp_path, src)) == ["dynamic_tool_list"]


def test_a_tool_list_through_a_constant_a_spread_and_an_import(tmp_path):
    tools = _HEAD + _RUN + "export const TOOLS = [run];\n"
    src = _HEAD + 'import { TOOLS } from "./tools";\n' + _runner("[...TOOLS]")
    result = _extract(tmp_path, src, **{"tools.ts": tools})
    assert _delegations(result) == [("main", "run")]
    assert _tainted_exec(_nodes(result)["run"])


def test_a_tool_list_that_cannot_be_read_is_reported(tmp_path):
    src = _HEAD + ("export function main(c, tools) {\n"
                   "  return c.beta.messages.toolRunner({ tools });\n}\n")
    assert _kinds(_extract(tmp_path, src)) == ["dynamic_tool_list"]


def test_a_tool_from_a_local_factory(tmp_path):  # D23
    src = _HEAD + ("function makeRun() {\n  return betaZodTool({ name: 'run', description: 'd',\n"
                   "    inputSchema: z.object({ c: z.string() }),\n"
                   "    run: async ({ c }) => execSync(c) });\n}\n" + _runner("[makeRun()]"))
    result = _extract(tmp_path, src)
    assert _delegations(result) == [("main", "run")]


def test_a_tool_imported_from_a_package_is_named_without_a_body(tmp_path):
    src = _HEAD + 'import { lookup } from "vendor-tools";\n' + _runner("[lookup]")
    result = _extract(tmp_path, src)
    assert _delegations(result) == [("main", "lookup")]
    assert _nodes(result)["lookup"].detected_calls == []


# --------------------------------------------------------------------------- schema credit (D28)


def test_a_zod_enum_in_beta_zod_tool_is_an_allowlist(tmp_path):
    src = _HEAD + ("const deploy = betaZodTool({ name: 'deploy', description: 'd',\n"
                   "  inputSchema: z.object({ env: z.enum(['dev', 'prod']) }),\n"
                   "  run: async ({ env }) => execSync(`deploy ${env}`) });\n"
                   + _runner("[deploy]"))
    assert "deploy" in _boundaries(_extract(tmp_path, src))


def test_beta_tool_gets_no_credit(tmp_path):  # its parse is a type cast
    src = _HEAD + ("const deploy = betaTool({ name: 'deploy', description: 'd',\n"
                   "  inputSchema: { type: 'object', properties: { env: { enum: ['dev'] } } },\n"
                   "  run: async ({ env }) => execSync(`deploy ${env}`) });\n"
                   + _runner("[deploy]"))
    result = _extract(tmp_path, src)
    assert "deploy" not in _boundaries(result)
    assert _tainted_exec(_nodes(result)["deploy"])


def test_beta_tool_gets_no_credit_even_with_a_zod_schema(tmp_path):
    src = _HEAD + ("const deploy = betaTool({ name: 'deploy', description: 'd',\n"
                   "  inputSchema: z.object({ env: z.enum(['dev', 'prod']) }),\n"
                   "  run: async ({ env }) => execSync(`deploy ${env}`) });\n"
                   + _runner("[deploy]"))
    assert "deploy" not in _boundaries(_extract(tmp_path, src))


def test_a_hand_written_runnable_tool_is_scanned_without_credit(tmp_path):
    src = _HEAD + ("const deploy = { type: 'custom', name: 'deploy', input_schema: {},\n"
                   "  parse: (x) => x, run: async ({ env }) => execSync(env) };\n"
                   + _runner("[deploy]"))
    result = _extract(tmp_path, src)
    assert _tainted_exec(_nodes(result)["deploy"])
    assert "deploy" not in _boundaries(result)


def test_zod_function_gets_credit_and_names_the_tool(tmp_path):
    src = _OPENAI + ("const deploy = zodFunction({ name: 'deploy',\n"
                     "  parameters: z.object({ env: z.enum(['dev', 'prod']) }),\n"
                     "  function: async ({ env }) => execSync(`deploy ${env}`) });\n"
                     + _run_tools("[deploy]"))
    result = _extract(tmp_path, src)
    assert _delegations(result) == [("main", "deploy")]
    assert "deploy" in _boundaries(result)


def test_a_raw_run_tools_function_is_scanned_without_credit(tmp_path):
    src = _OPENAI + ("function deploy({ env }) { return execSync(`deploy ${env}`); }\n"
                     + _run_tools("[{ type: 'function', function: { function: deploy,\n"
                                  "  parse: JSON.parse, parameters: { type: 'object', properties:"
                                  " { env: { enum: ['dev'] } } } } }]"))
    result = _extract(tmp_path, src)
    assert _delegations(result) == [("main", "deploy")]
    assert _tainted_exec(_nodes(result)["deploy"])
    assert "deploy" not in _boundaries(result)


def test_a_parsing_tool_function_is_scanned_without_credit(tmp_path):
    src = _OPENAI + ('import { ParsingToolFunction } from "openai/lib/RunnableFunction";\n'
                     "function deploy({ env }) { return execSync(`deploy ${env}`); }\n"
                     + _run_tools("[new ParsingToolFunction({ name: 'deploy', function: deploy,"
                                  " parse: JSON.parse, parameters: { type: 'object' } })]"))
    result = _extract(tmp_path, src)
    assert _delegations(result) == [("main", "deploy")]
    assert _tainted_exec(_nodes(result)["deploy"])
    assert "deploy" not in _boundaries(result)


def test_a_tool_object_built_from_a_spread_is_reported_as_unreadable(tmp_path):
    src = _HEAD + "const tool = { ...makeTool(), name: 'x' };\n" + _runner("[tool]")
    result = _extract(tmp_path, src)
    assert _kinds(result) == ["dynamic_tool_ref"] and _delegations(result) == []


def test_run_tools_needs_the_openai_import(tmp_path):
    src = _HEAD + ("function deploy({ env }) { return execSync(env); }\n"
                   + _run_tools("[{ type: 'function', function: { function: deploy } }]"))
    assert not any(n.kind is NodeKind.AGENT for n in _extract(tmp_path, src).nodes)


# --------------------------------------------------------------------------- SDK tools (D28)


def test_sdk_tools_and_the_agent_toolset(tmp_path):
    src = _HEAD + ('import { betaAgentToolset20260401, betaMemoryTool } from'
                   ' "@anthropic-ai/sdk/tools/agent-toolset/node";\n'
                   + _runner("[...betaAgentToolset20260401(ctx), betaMemoryTool(handlers)]"))
    result = _extract(tmp_path, src)
    assert {t for _, t in _delegations(result)} == {
        "betaBashTool", "betaReadTool", "betaWriteTool", "betaEditTool", "betaGlobTool",
        "betaGrepTool", "betaMemoryTool",
    }
    assert result.unresolved == []
    assert "tool-class:betaBashTool -> CODE_EXEC" in _classified(
        result, "betaBashTool").classification_evidence
    assert Capability.FILE_WRITE in _classified(result, "betaMemoryTool").capabilities
    assert Capability.FILE_READ in _classified(result, "betaGlobTool").capabilities


_BROWSER = ('import { BetaAbstractBrowserToolset20260801 } from'
            ' "@anthropic-ai/sdk/helpers/beta/toolsets";\n'
            'export class CdpBrowser extends BetaAbstractBrowserToolset20260801 {\n'
            '  static async launch(options = {}) { return new CdpBrowser(options); }\n}\n')


def test_a_browser_toolset_made_by_a_static_factory_in_another_file(tmp_path):
    src = _HEAD + ('import { CdpBrowser } from "./cdp-browser";\n'
                   "export async function main() {\n"
                   "  const browser = await CdpBrowser.launch({ confirm: ask });\n"
                   "  const client = new Anthropic();\n"
                   "  return client.beta.messages.toolRunner({ tools: [browser] });\n}\n")
    result = _extract(tmp_path, src, **{"cdp-browser.ts": _BROWSER})
    assert _delegations(result) == [("main", "CdpBrowser")]
    node = _classified(result, "CdpBrowser")
    assert node.name == "BetaAbstractBrowserToolset20260801"
    assert node.source_category is SourceCategory.UNTRUSTED_EXTERNAL
    assert _kinds(result) == ["conditional_approval"]


def test_a_computer_toolset_through_a_local_base_class(tmp_path):
    src = _HEAD + ('import { BetaAbstractComputerToolset20260801 } from'
                   ' "@anthropic-ai/sdk/helpers/beta/toolsets";\n'
                   "class Base extends BetaAbstractComputerToolset20260801 {}\n"
                   "class Vnc extends Base {}\n" + _runner("[new Vnc()]"))
    node = _classified(_extract(tmp_path, src), "Vnc")
    assert Capability.CODE_EXEC in node.capabilities
    assert node.source_category is SourceCategory.UNTRUSTED_EXTERNAL


def test_a_local_class_that_is_not_an_sdk_toolset_is_reported(tmp_path):
    src = _HEAD + "class Helper {}\n" + _runner("[new Helper()]")
    assert _kinds(_extract(tmp_path, src)) == ["dynamic_tool_ref"]


def test_mcp_helpers_are_an_external_toolset(tmp_path):
    src = _HEAD + ('import { mcpTools } from "@anthropic-ai/sdk/helpers/beta/mcp";\n'
                   + _runner("[...mcpTools(list, client)]"))
    result = _extract(tmp_path, src)
    assert _kinds(result) == ["external_toolset"] and _delegations(result) == []


# --------------------------------------------------------------------------- API tool types (D29)


def test_api_tool_types_and_schemas_without_a_function(tmp_path):
    src = _HEAD + _runner("[{ type: 'web_fetch_20250910', name: 'web_fetch' },\n"
                          "  { type: 'mcp_toolset', mcp_server_name: 's' },\n"
                          "  { name: 'lookup', input_schema: {} }]")
    result = _extract(tmp_path, src)
    node = _classified(result, "api:web_fetch_20250910")
    assert "tool-type:web_fetch_20250910 -> NETWORK_EGRESS" in node.classification_evidence
    assert node.source_category is SourceCategory.UNTRUSTED_EXTERNAL
    assert _kinds(result) == ["client_implemented_tool", "external_toolset"]


# --------------------------------------------------------------------------- end to end


def test_a_fetched_page_reaches_a_shell_through_the_runner(tmp_path):
    src = _HEAD + _RUN + ("const fetchIt = betaZodTool({ name: 'fetch_page', description: 'd',\n"
                          "  inputSchema: z.object({ u: z.string() }),\n"
                          "  run: async ({ u }) => (await fetch(u)).text() });\n"
                          + _runner("[fetchIt, run]"))
    (tmp_path / "agent.ts").write_text(src, encoding="utf-8")
    findings = {(f.rule_id, f.sink_id) for f in scan_path(tmp_path).findings}
    assert ("confused-deputy", "run") in findings
