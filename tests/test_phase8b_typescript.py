"""Phase 8b, TypeScript: generic node actions and tool functions (`fn<T>`), and gaps located in
the file their line belongs to.

1.7 read `addNode("human", humanNode<S, U>)` as an action it could not find
(`unresolved_node_action`): the `interrupt()` in `humanNode` was never seen, and every path through
it was reported. And a gap found while reading a body in another module (a node's
`.bindTools([...])`, a `Command` in an imported node, a tool list a function of another file
returns) carried the graph file's name with the other file's line.
"""

from pathlib import Path

import pytest

from agent_boundary_scan.extraction import typescript
from agent_boundary_scan.pipeline import scan_path

pytestmark = pytest.mark.skipif(not typescript.available(), reason="needs the ts extra")

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
_TS_SUFFIXES = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")

_LG = ('import { StateGraph, START, END, Command, interrupt } from "@langchain/langgraph";\n'
       'import { execSync } from "node:child_process";\n')
_GRAPH = ('const builder = new StateGraph(State)\n'
          '  .addNode("fetch", fetchNode)\n'
          '  .addNode("human", {action})\n'
          '  .addNode("shell", shellNode)\n'
          '  .addEdge(START, "fetch")\n'
          '  .addEdge("fetch", "human")\n'
          '  .addEdge("human", "shell")\n'
          '  .addEdge("shell", END);\n'
          'export const graph = builder.compile();\n')
_FETCH_NODE = ('async function fetchNode(state: any) {\n'
               '  const r = await fetch(state.url);\n  return { cmd: await r.text() };\n}\n')
_HUMAN_NODE = ('async function humanNode<S, U>(state: S): Promise<U> {\n'
               '  const ok = interrupt({ question: "run?" });\n  return ok as U;\n}\n')
_SHELL_NODE = 'async function shellNode(state: any) {\n  execSync(state.cmd);\n  return {};\n}\n'


def _write(root: Path, files: dict[str, str]) -> Path:
    for rel, source in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    return root


def _gaps(result, kind: str):
    return [(Path(u.file).name, u.line) for u in result.unresolved if u.kind == kind]


def _line(path: Path, needle: str) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    return next(i for i, line in enumerate(lines, 1) if needle in line)


# --------------------------------------------------------------------------- generic actions


@pytest.mark.parametrize("action", [
    "humanNode<State, Update>",  # an instantiation expression: the 1.7 miss
    "humanNode<State>",
    "(humanNode<State, Update>)",
    "humanNode<State, Update> as any",
    "humanNode as any",
    "humanNode satisfies Fn",
    "humanNode!",
])
def test_an_interrupt_in_a_wrapped_node_action_guards_the_path(tmp_path, action):
    source = _LG + _FETCH_NODE + _HUMAN_NODE + _SHELL_NODE + _GRAPH.replace("{action}", action)
    result = scan_path(_write(tmp_path, {"graph.ts": source}) / "graph.ts")
    assert result.findings == []
    assert result.unresolved == []


def test_the_same_graph_without_the_interrupt_is_still_flagged(tmp_path):
    # Control: unwrapping must find the body, not clear the node. A generic action whose body
    # does not pause leaves the fetch -> shell path open.
    no_pause = _HUMAN_NODE.replace('interrupt({ question: "run?" })', "state")
    source = _LG + _FETCH_NODE + no_pause + _SHELL_NODE + _GRAPH.replace(
        "{action}", "humanNode<State, Update>")
    result = scan_path(_write(tmp_path, {"graph.ts": source}) / "graph.ts")
    assert [f.rule_id for f in result.findings] == ["confused-deputy"]
    assert result.unresolved == []


def test_a_generic_action_whose_body_runs_a_shell_is_a_sink(tmp_path):
    shell = ('async function shellNode<S>(state: S) {\n'
             '  execSync((state as any).cmd);\n  return {};\n}\n')
    graph = _GRAPH.replace("{action}", "shellNode<State>").replace(
        '.addNode("shell", shellNode)\n', "").replace('"human", "shell"', '"human", END')
    graph = graph.replace('.addEdge("shell", END);\n', ";\n")
    source = _LG + _FETCH_NODE + shell + graph
    result = scan_path(_write(tmp_path, {"graph.ts": source}) / "graph.ts")
    assert [f.rule_id for f in result.findings] == ["confused-deputy"]
    assert [f.sink_id for f in result.findings] == ["human"]


def test_a_generic_action_imported_from_another_file(tmp_path):
    # The social-media-agent shape: the generic node is exported by a shared module.
    human = ('import { interrupt } from "@langchain/langgraph";\n'
             "export " + _HUMAN_NODE)
    source = (_LG + 'import { humanNode } from "./nodes/human";\n' + _FETCH_NODE + _SHELL_NODE
              + _GRAPH.replace("{action}", "humanNode<State, Update>"))
    root = _write(tmp_path, {"graph.ts": source, "nodes/human.ts": human})
    result = scan_path(root)
    assert result.findings == []
    assert result.unresolved == []


def test_the_generic_node_fixture():
    result = scan_path(_FIXTURES / "safe" / "langgraphjs_generic_human_node.ts")
    assert result.findings == []
    assert result.unresolved == []


def test_an_ai_sdk_tool_with_a_generic_execute_function(tmp_path):
    source = ('import { generateText, tool } from "ai";\n'
              'import { execSync } from "node:child_process";\nimport { z } from "zod";\n'
              "async function runIt<T>({ c }: { c: string }) { return execSync(c); }\n"
              "const run = tool({ inputSchema: z.object({ c: z.string() }),"
              " execute: runIt<string> });\n"
              "const fetchIt = tool({ inputSchema: z.object({ u: z.string() }),"
              " execute: async ({ u }) => (await fetch(u)).text() });\n"
              "export async function POST() {\n"
              "  return generateText({ model, tools: { run, fetchIt } });\n}\n")
    result = scan_path(_write(tmp_path, {"route.ts": source}) / "route.ts")
    assert "unresolved_handler" not in [u.kind for u in result.unresolved]
    assert {(f.rule_id, f.sink_id) for f in result.findings} >= {("confused-deputy", "run")}


def test_an_openai_agents_tool_with_a_generic_execute_function(tmp_path):
    source = ('import { Agent, tool, webSearchTool } from "@openai/agents";\n'
              'import { execSync } from "node:child_process";\nimport { z } from "zod";\n'
              "async function runIt<T>({ c }: { c: string }) { return execSync(c); }\n"
              'const run = tool({ name: "run", description: "d",\n'
              "  parameters: z.object({ c: z.string() }), execute: runIt<string> });\n"
              "export const a = new Agent({ name: 'A', tools: [webSearchTool(), run] });\n")
    result = scan_path(_write(tmp_path, {"agent.ts": source}) / "agent.ts")
    assert "unresolved_handler" not in [u.kind for u in result.unresolved]
    assert {(f.rule_id, f.sink_id) for f in result.findings} >= {("confused-deputy", "run")}


# --------------------------------------------------------------------------- gap locations


def test_a_bind_tools_object_in_a_node_of_another_file(tmp_path):
    # social-media-agent / open-canvas: `.bindTools([{ name, schema }])` in a node module.
    node = ('export async function callModel(state: any) {\n'
            '  const model = llm\n'
            '    .bindTools([\n'
            '      { name: "rewrite_post", description: "d", schema: s },\n'
            '    ]);\n'
            '  return {};\n}\n')
    graph = ('import { StateGraph, START, END } from "@langchain/langgraph";\n'
             'import { callModel } from "./nodes/call-model";\n'
             "export const g = new StateGraph(S)\n"
             '  .addNode("callModel", callModel)\n'
             '  .addEdge(START, "callModel")\n  .compile();\n')
    root = _write(tmp_path, {"graph.ts": graph, "nodes/call-model.ts": node})
    result = scan_path(root)
    assert _gaps(result, "dynamic_tool_ref") == [
        ("call-model.ts", _line(root / "nodes/call-model.ts", "rewrite_post"))]


def test_a_command_goto_in_a_node_of_another_file(tmp_path):
    node = ('import { Command } from "@langchain/langgraph";\n'
            'export async function router(state: any) {\n'
            '  return new Command({ goto: state.next });\n}\n')
    graph = ('import { StateGraph, START } from "@langchain/langgraph";\n'
             'import { router } from "./router";\n'
             "export const g = new StateGraph(S)\n"
             '  .addNode("router", router)\n  .addEdge(START, "router")\n  .compile();\n')
    root = _write(tmp_path, {"graph.ts": graph, "router.ts": node})
    result = scan_path(root)
    assert _gaps(result, "dynamic_command_goto") == [
        ("router.ts", _line(root / "router.ts", "new Command"))]


_TOOLS_FILE = ("export function getTools(names: string[]) {\n"
               "  return names\n"
               "    .filter((n) => n in ALL)\n"
               "    .map((n) => ALL[n]);\n}\n")


def test_a_langgraph_tool_list_returned_by_a_function_of_another_file(tmp_path):
    # agents-from-scratch-ts: `new ToolNode(getTools())`, the list computed in tools.ts.
    graph = ('import { StateGraph, START } from "@langchain/langgraph";\n'
             'import { ToolNode } from "@langchain/langgraph/prebuilt";\n'
             'import { getTools } from "./tools";\n'
             "const toolNode = new ToolNode(getTools(x));\n"
             "export const g = new StateGraph(S)\n"
             '  .addNode("tools", toolNode)\n  .addEdge(START, "tools")\n  .compile();\n')
    root = _write(tmp_path, {"graph.ts": graph, "tools.ts": _TOOLS_FILE})
    result = scan_path(root)
    assert _gaps(result, "dynamic_tool_list") == [("tools.ts", 2)]


def test_an_ai_sdk_tool_set_returned_by_a_function_of_another_file(tmp_path):
    route = ('import { generateText } from "ai";\nimport { getTools } from "./tools";\n'
             "export async function POST() {\n"
             "  return generateText({ model, tools: getTools(x) });\n}\n")
    root = _write(tmp_path, {"route.ts": route, "tools.ts": _TOOLS_FILE})
    result = scan_path(root)
    assert _gaps(result, "dynamic_tool_list") == [("tools.ts", 2)]


def test_an_openai_agents_tool_list_returned_by_a_function_of_another_file(tmp_path):
    agent = ('import { Agent } from "@openai/agents";\nimport { getTools } from "./tools";\n'
             "export const a = new Agent({ name: 'A', tools: getTools(x) });\n")
    root = _write(tmp_path, {"agent.ts": agent, "tools.ts": _TOOLS_FILE})
    result = scan_path(root)
    assert _gaps(result, "dynamic_tool_list") == [("tools.ts", 2)]


def test_a_runner_tool_list_returned_by_a_function_of_another_file(tmp_path):
    main = ('import Anthropic from "@anthropic-ai/sdk";\nimport { getTools } from "./tools";\n'
            "export function main(c: Anthropic) {\n"
            "  return c.beta.messages.toolRunner({ model: 'm', tools: getTools(x) });\n}\n")
    root = _write(tmp_path, {"main.ts": main, "tools.ts": _TOOLS_FILE})
    result = scan_path(root)
    assert _gaps(result, "dynamic_tool_list") == [("tools.ts", 2)]


def test_a_tool_list_gap_in_the_same_file_stays_at_the_use_site(tmp_path):
    # Unchanged from 1.7: the gap points at the call that uses the list.
    route = ('import { generateText } from "ai";\n'
             "export async function POST(tools: any) {\n"
             "  return generateText({\n    model,\n    tools,\n  });\n}\n")
    root = _write(tmp_path, {"route.ts": route})
    result = scan_path(root / "route.ts")
    assert _gaps(result, "dynamic_tool_list") == [("route.ts", 3)]


def _ts_fixtures() -> list[Path]:
    out = []
    for kind in ("vulnerable", "safe"):
        for entry in sorted((_FIXTURES / kind).iterdir()):
            if entry.suffix in _TS_SUFFIXES or (
                entry.is_dir() and any(f.suffix in _TS_SUFFIXES for f in entry.rglob("*"))
            ):
                out.append(entry)
    return out


@pytest.mark.parametrize("fixture", _ts_fixtures(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_typescript_gap_line_exists_in_its_file(fixture):
    # Independent of how the gap was found: its line is a line of the file it names.
    for gap in scan_path(fixture).unresolved:
        if gap.line is None or not gap.file.endswith(_TS_SUFFIXES):
            continue
        lines = Path(gap.file).read_text(encoding="utf-8").splitlines()
        assert 1 <= gap.line <= len(lines), gap


@pytest.mark.parametrize("element", ["searchTool as any", "searchTool!", "searchTool<Q>"])
def test_a_wrapped_package_tool_is_named_after_its_variable(tmp_path, element):
    # The name hint is the identifier, not the wrapper's text ("searchTool as any").
    source = ('import { createReactAgent } from "@langchain/langgraph/prebuilt";\n'
              'import { searchTool } from "some-search-package";\n'
              f"export const agent = createReactAgent({{ llm, tools: [{element}] }});\n")
    path = _write(tmp_path, {"agent.ts": source}) / "agent.ts"
    extracted = typescript.parse_javascript_source(path, typescript.JsProject([path]))
    assert sorted(n.id for n in extracted.nodes) == ["agent", "searchTool"]
    assert extracted.unresolved == []


def test_a_runner_tool_named_after_its_wrapped_run_function(tmp_path):
    source = ('import Anthropic from "@anthropic-ai/sdk";\n'
              "async function doRun({ c }: any) { return c; }\n"
              "export function main(c: Anthropic) {\n"
              "  return c.beta.messages.toolRunner({ model: 'm', tools: [\n"
              '    { description: "d", input_schema: {}, run: doRun as any },\n  ] });\n}\n')
    path = _write(tmp_path, {"main.ts": source}) / "main.ts"
    extracted = typescript.parse_javascript_source(path, typescript.JsProject([path]))
    assert sorted(n.id for n in extracted.nodes) == ["doRun", "main"]
