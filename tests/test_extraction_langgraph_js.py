"""LangGraph.js and LangChain JS extraction (roadmap Phase 4a, decisions D19, D20, D21)."""

from pathlib import Path

import pytest

from agent_boundary_scan.config import Config
from agent_boundary_scan.extraction import typescript
from agent_boundary_scan.graph.builder import build_graph
from agent_boundary_scan.ir import END_ID, START_ID, EdgeKind, Language, NodeKind
from agent_boundary_scan.pipeline import scan_path
from agent_boundary_scan.rules.boundaries import detect_boundaries

pytestmark = pytest.mark.skipif(not typescript.available(), reason="needs the ts extra")

_LG = 'import { StateGraph, START, END, Command, Send, interrupt } from "@langchain/langgraph";\n'
_PRE = 'import { ToolNode, createReactAgent } from "@langchain/langgraph/prebuilt";\n'
_CORE = 'import { tool, DynamicStructuredTool, StructuredTool } from "@langchain/core/tools";\n'
_LC = 'import { createAgent, humanInTheLoopMiddleware } from "langchain";\n'
_SHELL = 'import { execSync } from "node:child_process";\nimport { z } from "zod";\n'
_HEAD = _LG + _PRE + _CORE + _LC + _SHELL
_RUN = ('const run = tool(async ({ c }) => execSync(c), '
        '{ name: "run", schema: z.object({ c: z.string() }) });\n')
_FETCH = ('const fetchIt = tool(async ({ u }) => (await fetch(u)).text(), '
          '{ name: "fetch_it", schema: z.object({ u: z.string() }) });\n')


def _extract(tmp_path: Path, body: str, name: str = "g.ts", **others: str):
    for rel, source in {name: body, **{k.replace("__", "/"): v for k, v in others.items()}}.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    files = [f for f in tmp_path.rglob("*") if f.is_file()]
    return typescript.parse_javascript_source(tmp_path / name, typescript.JsProject(files))


def _nodes(result):
    return {n.id: n for n in result.nodes}


def _edges(result, kind=EdgeKind.CALL):
    return sorted((e.source, e.target) for e in result.edges if e.kind is kind)


def _kinds(result):
    return sorted(u.kind for u in result.unresolved)


def _boundaries(result):
    build_graph(result)
    return set(detect_boundaries(build_graph(result), Config()))


# --------------------------------------------------------------------------- graphs


@pytest.mark.parametrize("build", [
    # chained on the constructor
    'const g = new StateGraph(S).addNode("a", fa).addNode("b", fb)'
    '.addEdge(START, "a").addEdge("a", "b").addEdge("b", END);',
    # on a variable
    'const g = new StateGraph(S);\ng.addNode("a", fa);\ng.addNode("b", fb);\n'
    'g.addEdge(START, "a");\ng.addEdge("a", "b");\ng.addEdge("b", END);',
    # object form, then edges on the chained result
    'const g = new StateGraph(S).addNode({ a: fa, b: fb });\n'
    'g.addEdge(START, "a").addEdge("a", "b").addEdge("b", "__end__");',
    # array form and a sequence
    'new StateGraph(S).addSequence([["a", fa], ["b", fb]]).addEdge(START, "a").addEdge("b", END);',
])
def test_graph_forms(tmp_path, build):
    source = _HEAD + "async function fa(s) { return s; }\nconst fb = async (s) => s;\n" + build
    result = _extract(tmp_path, source)
    assert sorted(_nodes(result)) == ["a", "b"]
    assert _edges(result) == sorted([(START_ID, "a"), ("a", "b"), ("b", END_ID)])
    assert all(n.kind is NodeKind.AGENT and n.language is Language.JAVASCRIPT
               for n in result.nodes)
    assert result.unresolved == []


def test_join_edge_and_conditional_edges(tmp_path):
    source = _HEAD + (
        "const f = async (s) => s;\n"
        'const g = new StateGraph(S).addNode("a", f).addNode("b", f).addNode("c", f)'
        '.addEdge(["a", "b"], "c")'
        '.addConditionalEdges("a", route, { yes: "b", no: END })'
        '.addConditionalEdges({ source: "b", path: route, pathMap: ["c"] });\n'
    )
    result = _extract(tmp_path, source)
    assert _edges(result) == sorted([("a", "c"), ("b", "c"), ("a", "b"), ("a", END_ID),
                                     ("b", "c")])


@pytest.mark.parametrize("build,kind", [
    ('g.addConditionalEdges("a", route);', "dynamic_conditional_edges"),
    ("g.addNode(nameOf(), f);", "dynamic_node_name"),
    ('g.addEdge(pick(), "a");', "dynamic_edge"),
    ('g.addNode("a", someImportedRunnable);', "unresolved_node_action"),
])
def test_what_cannot_be_read_is_reported(tmp_path, build, kind):
    source = _HEAD + "const f = async (s) => s;\nconst g = new StateGraph(S);\n" + build
    assert kind in _kinds(_extract(tmp_path, source))


def _action_gaps(result):
    return [u.detail for u in result.unresolved if u.kind == "unresolved_node_action"]


def test_a_compiled_subgraph_as_a_node_names_its_builder(tmp_path):
    # D34 (was a D32 gap): the node's action is the subgraph, keyed as the subgraph's own nodes.
    source = _HEAD + ("const f = async (s) => s;\n"
                      'const sub = new StateGraph(S).addNode("x", f).compile();\n'
                      'const g = new StateGraph(S).addNode("inner", sub);\n')
    result = _extract(tmp_path, source)
    nodes = _nodes(result)
    assert {"x", "inner"} <= set(nodes)
    assert _action_gaps(result) == []
    lines = source.splitlines()
    sub_line = next(i for i, s in enumerate(lines, 1) if s.startswith("const sub"))
    assert nodes["x"].graph.endswith(f":{sub_line}")
    assert nodes["inner"].graph.endswith(f":{sub_line + 1}")
    assert nodes["inner"].subgraph == nodes["x"].graph
    assert nodes["x"].subgraph is None


@pytest.mark.parametrize("build", [
    # compiled inline
    'const g = new StateGraph(S).addNode(\n  "inner",\n'
    '  new StateGraph(S).addNode("x", f).compile(),\n);\n',
    # builder on a variable, compiled with options
    'const b = new StateGraph(S);\nb.addNode("x", f);\nconst sub = b.compile({ checkpointer });\n'
    'const g = new StateGraph(S).addNode("inner", sub);\n',
    # object form
    'const sub = new StateGraph(S).addNode("x", f).compile();\n'
    "const g = new StateGraph(S).addNode({ inner: sub });\n",
])
def test_compiled_subgraph_forms(tmp_path, build):
    result = _extract(tmp_path, _HEAD + "const f = async (s) => s;\n" + build)
    nodes = _nodes(result)
    assert nodes["inner"].subgraph is not None
    assert nodes["inner"].subgraph == nodes["x"].graph
    assert nodes["inner"].subgraph != nodes["inner"].graph
    assert _action_gaps(result) == []


def test_an_imported_compiled_subgraph_has_the_key_of_its_defining_file(tmp_path):
    # The social-media-agent shape: compiled in one file, added as a node in another.
    sub = _HEAD + ("const f = async (s) => s;\n"
                   'const subBuilder = new StateGraph(S)\n  .addNode("x", f)\n'
                   '  .addEdge(START, "x");\n'
                   "export const subGraph = subBuilder.compile();\n")
    parent = _HEAD + ('import { subGraph } from "./agents/sub.js";\n'
                      'const g = new StateGraph(S).addNode("inner", subGraph)'
                      '.addEdge(START, "inner").compile();\n')
    outer = _extract(tmp_path, parent, **{"agents/sub.ts": sub})
    project = typescript.JsProject([f for f in tmp_path.rglob("*") if f.is_file()])
    inner = typescript.parse_javascript_source(tmp_path / "agents" / "sub.ts", project)
    assert _action_gaps(outer) == []
    assert {n.graph for n in inner.nodes} == {_nodes(outer)["inner"].subgraph}
    assert _nodes(outer)["inner"].subgraph.startswith(str(tmp_path / "agents" / "sub.ts") + ":")


def test_a_long_builder_chain_is_followed_to_the_end(tmp_path):
    # Each chained call used to count toward the variable-hop limit, so the last calls of a long
    # chain (and the key of a graph compiled from it) were silently lost.
    adds = "".join(f'\n  .addNode("n{i}", f)' for i in range(10))
    edges = "".join(f'\n  .addEdge("n{i}", END)' for i in range(10))
    source = _HEAD + ("const f = async (s) => s;\n"
                      f"const wf = new StateGraph(S){adds}{edges};\n"
                      "const sub = wf.compile();\n"
                      'const g = new StateGraph(S).addNode("inner", sub);\n')
    result = _extract(tmp_path, source)
    assert _edges(result) == sorted((f"n{i}", END_ID) for i in range(10))
    assert _nodes(result)["inner"].subgraph == _nodes(result)["n0"].graph


def test_a_compiled_subgraph_whose_builder_is_unknown_is_still_reported(tmp_path):
    # D32 kept: a builder passed in as a parameter has no key to inline.
    source = _HEAD + ("function wrap(b) {\n"
                      '  return new StateGraph(S).addNode("inner", b.compile());\n}\n')
    result = _extract(tmp_path, source)
    assert _nodes(result)["inner"].subgraph is None
    assert _action_gaps(result) == ["inner: compiled subgraph b.compile()"]


@pytest.mark.parametrize("run", [
    "await sub.invoke(s)", "await sub.stream(s)", "sub.streamEvents(s, { version: 'v2' })",
    "await sub.batch([s])",
])
def test_a_node_body_running_a_compiled_graph_names_it(tmp_path, run):
    source = _HEAD + ("const f = async (s) => s;\n"
                      'const sub = new StateGraph(S).addNode("x", f).compile();\n'
                      f"async function step(s) {{ const a = {run}; await sub.invoke(a); "
                      "return a; }\n"
                      'const g = new StateGraph(S).addNode("step", step).compile();\n')
    result = _extract(tmp_path, source)
    nodes = _nodes(result)
    assert nodes["step"].invokes_subgraphs == [nodes["x"].graph]  # once, though run twice
    assert nodes["step"].subgraph is None
    assert _action_gaps(result) == []


def test_body_invocations_are_sorted_and_cross_files(tmp_path):
    def graph(node):
        return _HEAD + (f'const f = async (s) => s;\nexport const g{node} = '
                        f'new StateGraph(S).addNode("{node}", f).compile();\n')
    parent = _HEAD + ('import { gb } from "./b.js";\nimport { ga } from "./a.js";\n'
                      "async function step(s) { await gb.invoke(s); return ga.invoke(s); }\n"
                      'new StateGraph(S).addNode("step", step).compile();\n')
    result = _extract(tmp_path, parent, **{"a.ts": graph("a"), "b.ts": graph("b")})
    keys = _nodes(result)["step"].invokes_subgraphs
    assert keys == sorted(keys) and len(keys) == 2
    assert keys[0].startswith(str(tmp_path / "a.ts") + ":")


def test_a_tool_body_running_a_compiled_graph_names_it(tmp_path):
    source = _HEAD + ("const f = async (s) => s;\n"
                      'const sub = new StateGraph(S).addNode("x", f).compile();\n'
                      "const research = tool(async ({ q }) => sub.invoke({ q }), "
                      '{ name: "research", schema: z.object({ q: z.string() }) });\n'
                      "createReactAgent({ llm, tools: [research] });\n")
    result = _extract(tmp_path, source)
    assert _nodes(result)["research"].invokes_subgraphs == [_nodes(result)["x"].graph]


def test_a_body_running_an_unknown_compiled_graph_is_reported(tmp_path):
    source = _HEAD + ("function make(b) {\n  const sub = b.compile();\n"
                      '  return new StateGraph(S).addNode("n", async (s) => sub.invoke(s));\n}\n')
    result = _extract(tmp_path, source)
    assert _nodes(result)["n"].invokes_subgraphs == []
    assert _action_gaps(result) == ["n: invokes compiled subgraph sub"]


def test_invoking_what_is_not_a_compiled_graph_is_not_a_subgraph(tmp_path):
    # Models, agents (createReactAgent is modeled as an agent, not a compiled graph) and runnables
    # passed in are not subgraphs, and not gaps either.
    source = _HEAD + ("const agent = createReactAgent({ llm, tools: [] });\n"
                      "async function step(s, config) { await model.invoke(s); "
                      "await agent.invoke(s); await config.runnable.invoke(s); return s; }\n"
                      'new StateGraph(S).addNode("step", step).compile();\n')
    result = _extract(tmp_path, source)
    assert _nodes(result)["step"].invokes_subgraphs == []
    assert _action_gaps(result) == []


_OPS = ("async function execute(s) { execSync(s.t); return {}; }\n"
        'const b = new StateGraph(S).addNode("execute", execute).addEdge(START, "execute");\n')


@pytest.mark.parametrize(("factory", "use"), [
    # a local function declaration
    ("function buildOps() { return b.compile(); }\n", "buildOps()"),
    # an arrow function with an expression body
    ("const buildOps = () => b.compile();\n", "buildOps()"),
    # through a variable holding the call
    ("function buildOps() { return b.compile(); }\nconst ops = buildOps();\n", "ops"),
    # two returns of the same builder
    ("function buildOps(x) { if (x) return b.compile({ interruptBefore: [] });\n"
     "  return b.compile(); }\n", "buildOps(1)"),
])
def test_a_compiled_graph_returned_by_a_function_is_a_subgraph(tmp_path, factory, use):
    source = _HEAD + _OPS + factory + (
        f"async function step(s) {{ return {use}.invoke(s); }}\n"
        f'new StateGraph(S).addNode("ops", {use}).addNode("step", step).compile();\n')
    result = _extract(tmp_path, source)
    key = next(n.graph for n in result.nodes if n.id == "execute")
    assert _nodes(result)["ops"].subgraph == key
    assert _nodes(result)["step"].invokes_subgraphs == [key]
    assert _action_gaps(result) == []


def test_a_compiled_graph_returned_by_an_imported_function_is_a_subgraph(tmp_path):
    ops = _HEAD + _OPS + "export function buildOps() { return b.compile(); }\n"
    parent = _HEAD + ('import { buildOps } from "./ops";\nconst ops = buildOps();\n'
                      "async function step(s) { return ops.invoke(s); }\n"
                      'new StateGraph(S).addNode("sub", ops).addNode("step", step).compile();\n')
    result = _extract(tmp_path, parent, **{"ops.ts": ops})
    # the key the defining file's own extraction puts on the builder's nodes
    defined = typescript.parse_javascript_source(
        tmp_path / "ops.ts", typescript.JsProject([tmp_path / "ops.ts", tmp_path / "g.ts"]))
    key = next(n.graph for n in defined.nodes if n.id == "execute")
    assert key.startswith(str(tmp_path / "ops.ts") + ":")
    assert _nodes(result)["sub"].subgraph == key
    assert _nodes(result)["step"].invokes_subgraphs == [key]
    assert _action_gaps(result) == []


@pytest.mark.parametrize("factory", [
    # two returns of different builders: no single key to inline
    'function buildOps(x) { if (x) return b.compile();\n'
    '  return new StateGraph(S).addNode("other", execute).compile(); }\n',
    # a builder passed in: compiled, but whose builder is unknown
    "function buildOps(builder) { return builder.compile(); }\n",
    # one return compiled, one not
    "function buildOps(x) { if (x) return b.compile(); return execute; }\n",
])
def test_a_function_returning_an_unknown_compiled_graph_is_a_gap(tmp_path, factory):
    source = _HEAD + _OPS + factory + (
        "const ops = buildOps(1);\n"
        "async function step(s) { return ops.invoke(s); }\n"
        'new StateGraph(S).addNode("ops", ops).addNode("step", step).compile();\n')
    result = _extract(tmp_path, source)
    assert _nodes(result)["ops"].subgraph is None
    assert _nodes(result)["step"].invokes_subgraphs == []
    assert sorted(_action_gaps(result)) == ["ops: compiled subgraph ops",
                                            "step: invokes compiled subgraph ops"]


def test_a_function_returning_no_compiled_graph_is_not_a_subgraph(tmp_path):
    source = _HEAD + ("const makeModel = () => new ChatOpenAI({});\nconst model = makeModel();\n"
                      "async function step(s) { return model.invoke(s); }\n"
                      'new StateGraph(S).addNode("step", step).compile();\n')
    result = _extract(tmp_path, source)
    assert _nodes(result)["step"].invokes_subgraphs == []
    assert _action_gaps(result) == []


def test_only_langgraph_builders_are_read(tmp_path):
    other = ('import { StateGraph } from "./mine";\n'
             'const g = new StateGraph();\ng.addNode("a", f);\n')
    result = _extract(tmp_path, 'import "langchain";\n' + other, mine="")
    assert result.nodes == []


def test_a_file_without_langchain_imports_is_not_parsed(tmp_path):
    source = 'const g = new StateGraph(S);\ng.addNode("a", async () => eval("x"));\n'
    assert _extract(tmp_path, source).nodes == []


def test_a_syntax_error_is_reported_only_in_a_file_the_parser_claims(tmp_path):
    # mentions langchain (so the parser runs) without importing it (so it must decline)
    broken = '// like langchain\nconst g = new StateGraph(S);\ng.addNode("a", async () => {{{ );\n'
    assert "parse_error" not in _kinds(_extract(tmp_path, broken))
    assert "parse_error" in _kinds(_extract(tmp_path, _LG + broken, name="h.ts"))


# --------------------------------------------------------------------------- node bodies


def test_a_node_body_is_scanned_with_its_helpers(tmp_path):
    source = _HEAD + ("function helper(c) { execSync(c); }\n"
                      "async function work(s) { helper(s.cmd); return {}; }\n"
                      'new StateGraph(S).addNode("work", work);\n')
    node = _nodes(_extract(tmp_path, source))["work"]
    assert "child_process.execSync" in {c.qualified_name for c in node.detected_calls}


def test_command_send_and_ends_route(tmp_path):
    source = _HEAD + (
        "const f = async (s) => s;\n"
        'async function router(s) { return new Command({ goto: ["b", END] }); }\n'
        'async function fan(s) { return [new Send("c", s)]; }\n'
        'new StateGraph(S).addNode("a", router).addNode("f", fan)'
        '.addNode("b", f, { ends: ["c"] }).addNode("c", f);\n'
    )
    result = _extract(tmp_path, source)
    assert {("a", "b"), ("a", END_ID), ("f", "c"), ("b", "c")} <= set(_edges(result))


def test_dynamic_command_goto_is_reported(tmp_path):
    source = _HEAD + ('async function r(s) { return new Command({ goto: s.next }); }\n'
                      'new StateGraph(S).addNode("a", r);\n')
    assert "dynamic_command_goto" in _kinds(_extract(tmp_path, source))


def test_bind_tools_in_a_node_body_links_the_tools(tmp_path):
    source = _HEAD + _RUN + (
        "async function agent(s) { return model.bindTools([run]).invoke(s); }\n"
        'new StateGraph(S).addNode("agent", agent);\n')
    result = _extract(tmp_path, source)
    assert _edges(result, EdgeKind.DELEGATION) == [("agent", "run")]


@pytest.mark.parametrize("approval", [
    "async function review(s) { const ok = interrupt({ q: 1 }); return {}; }\n"
    'new StateGraph(S).addNode("review", review).compile();\n',
    "const review = async (s) => s;\n"
    'new StateGraph(S).addNode("review", review).compile({ interruptBefore: ["review"] });\n',
    "const review = async (s) => s;\n"
    'const g = new StateGraph(S).addNode("review", review);\n'
    'g.compile({ interruptAfter: "*" });\n',
])
def test_human_pauses_are_interrupt_points(tmp_path, approval):
    node = _nodes(_extract(tmp_path, _HEAD + approval))["review"]
    assert node.is_interrupt_point


def test_interrupt_from_another_package_is_not_a_pause(tmp_path):
    source = _HEAD.replace("interrupt }", "}") + (
        'import { interrupt } from "./mine";\n'
        "async function review(s) { interrupt(); return {}; }\n"
        'new StateGraph(S).addNode("review", review);\n'
    )
    assert not _nodes(_extract(tmp_path, source, mine="export function interrupt() {}"))[
        "review"].is_interrupt_point


# --------------------------------------------------------------------------- tools


def test_tool_node_wires_tools_and_scans_them_across_files(tmp_path):
    tools = _CORE + _SHELL + _RUN.replace("const run", "export const run")
    source = _HEAD + ('import { run as r } from "./tools";\n'
                      'const toolNode = new ToolNode([r]);\n'
                      'new StateGraph(S).addNode("tools", toolNode);\n')
    result = _extract(tmp_path, source, **{"tools.ts": tools})
    run = _nodes(result)["run"]
    assert run.kind is NodeKind.TOOL and run.provenance.file.endswith("tools.ts")
    assert _edges(result, EdgeKind.DELEGATION) == [("tools", "run")]
    assert any(c.tainted for c in run.detected_calls)


@pytest.mark.parametrize("definition,expected", [
    (_RUN, "run"),
    ('const run = new DynamicStructuredTool({ name: "run", schema: z.object({ c: z.string() }), '
     "func: async ({ c }) => execSync(c) });\n", "run"),
    ('class Run extends StructuredTool { name = "run"; schema = z.object({ c: z.string() }); '
     "async _call({ c }) { return execSync(c); } }\nconst run = new Run();\n", "run"),
    # no `name` option: the variable name
    ("const run = tool(async ({ c }) => execSync(c), { schema: z.object({ c: z.string() }) });\n",
     "run"),
])
def test_tool_definitions(tmp_path, definition, expected):
    source = _HEAD + definition + 'createReactAgent({ llm, tools: [run] });\n'
    node = _nodes(_extract(tmp_path, source))[expected]
    assert node.kind is NodeKind.TOOL
    assert any(c.qualified_name == "child_process.execSync" and c.tainted
               for c in node.detected_calls)


@pytest.mark.parametrize("definition,expected", [
    ('import { TavilySearch } from "@langchain/tavily";\n', "TavilySearch"),
    ('import { createRetrieverTool } from "langchain/tools/retriever";\n'
     'const docs = createRetrieverTool(retriever, { name: "search_docs" });\n', "search_docs"),
    ('import { searchTool } from "some-package";\n', "searchTool"),
])
def test_third_party_tools_are_named_without_a_body(tmp_path, definition, expected):
    element = {"TavilySearch": "new TavilySearch()", "search_docs": "docs",
               "searchTool": "searchTool"}[expected]
    source = _HEAD + definition + f"createReactAgent({{ llm, tools: [{element}] }});\n"
    node = _nodes(_extract(tmp_path, source))[expected]
    assert node.kind is NodeKind.TOOL and node.detected_calls == []


def test_a_headless_tool_is_reported_as_implemented_on_the_client(tmp_path):
    source = _HEAD.replace("import { createAgent,", "import { tool as lcTool, createAgent,") + (
        'const memoryPut = lcTool({ name: "memory_put", schema: z.object({ key: z.string() }) });\n'
        "createAgent({ model, tools: [memoryPut] });\n")
    result = _extract(tmp_path, source)
    node = _nodes(result)["memory_put"]
    assert node.kind is NodeKind.TOOL and node.detected_calls == []
    assert "client_implemented_tool" in _kinds(result)
    assert "unresolved_handler" not in _kinds(result)


def test_tool_lists_follow_constants_spreads_and_imports(tmp_path):
    lists = _CORE + _SHELL + _RUN + "export const base = [run];\n"
    source = _HEAD + _FETCH + ('import { base } from "./lists";\n'
                               "const all = [...base, fetchIt];\n"
                               "createReactAgent({ llm, tools: all });\n")
    result = _extract(tmp_path, source, **{"lists.ts": lists})
    assert {t for _, t in _edges(result, EdgeKind.DELEGATION)} == {"run", "fetch_it"}


@pytest.mark.parametrize("tools,kind", [
    ("loadTools()", "dynamic_tool_list"),
    ("[makeTool()]", "dynamic_tool_ref"),
])
def test_unreadable_tool_lists_are_reported(tmp_path, tools, kind):
    source = _HEAD + ("function makeTool() { return null; }\n"
                      f"createReactAgent({{ llm, tools: {tools} }});\n")
    assert kind in _kinds(_extract(tmp_path, source))


def test_a_tool_whose_function_cannot_be_found_is_reported(tmp_path):
    source = _HEAD + ('import { impl } from "some-package";\n'
                      'const t = tool(impl, { name: "t" });\n'
                      "createReactAgent({ llm, tools: [t] });\n")
    assert "unresolved_handler" in _kinds(_extract(tmp_path, source))


def test_tool_from_another_framework_is_not_read_as_langchain(tmp_path):
    source = _HEAD.replace("tool, ", "") + (
        'import { tool } from "ai";\n'
        "const t = tool({ execute: async ({ c }) => execSync(c) });\n"
        "createReactAgent({ llm, tools: [t] });\n")
    result = _extract(tmp_path, source)
    node = _nodes(result)["t"]
    # 4b reads AI SDK tools; LangChain must not read `ai`'s tool() as its own (no handler search)
    assert node.detected_calls == [] and "unresolved_handler" not in _kinds(result)


# --------------------------------------------------------------------------- schemas (D20)


@pytest.mark.parametrize("schema,boundary", [
    ('z.object({ c: z.enum(["ls", "pwd"]) })', True),
    ('z.object({ c: z.enum(["ls"]), note: z.string() })', True),  # D13 relaxed: note unused
    ("z.object({ c: z.string() })", False),
])
def test_zod_schemas_count_as_for_mcp_tools(tmp_path, schema, boundary):
    source = _HEAD + (f'const run = tool(async ({{ c, note }}) => {{ execSync(c); log(note); }}, '
                      f'{{ name: "run", schema: {schema} }});\n'
                      "createReactAgent({ llm, tools: [run] });\n")
    assert ("run" in _boundaries(_extract(tmp_path, source))) is boundary


def test_schema_credit_needs_a_complete_scan(tmp_path):
    # D20 with D13 relaxed: `note` goes down a helper chain past the budget, so its end is unread.
    chain = "".join(f"function f{i}(x) {{ f{i + 1}(x); }}\n" for i in range(150))
    source = _HEAD + chain + (
        'const run = tool(async ({ c, note }) => { execSync(c); f0(note); }, '
        '{ name: "run", schema: z.object({ c: z.enum(["ls"]), note: z.string() }) });\n'
        "createReactAgent({ llm, tools: [run] });\n")
    result = _extract(tmp_path, source)
    assert "analysis_limit" in _kinds(result)
    assert "run" not in _boundaries(result)


# --------------------------------------------------------------------------- agents (D21)


def test_standalone_agents_are_named_by_variable_or_line(tmp_path):
    source = _HEAD + _RUN + ("const helper = createReactAgent({ llm, tools: [run] });\n"
                             "export default createAgent({ model, tools: [run] });\n")
    result = _extract(tmp_path, source)
    assert {"helper", "createAgent@" + str(source.count("\n"))} <= set(_nodes(result))


def test_an_agent_used_as_a_node_is_not_also_standalone(tmp_path):
    source = _HEAD + _RUN + ("const worker = createAgent({ model, tools: [run] });\n"
                             'new StateGraph(S).addNode("worker_node", worker);\n')
    result = _extract(tmp_path, source)
    assert "worker" not in _nodes(result)
    assert _edges(result, EdgeKind.DELEGATION) == [("worker_node", "run")]


# --------------------------------------------------------------------------- approvals (D19)


def _hitl(setting: str) -> str:
    return _HEAD + _RUN + (
        "createAgent({ model, tools: [run], middleware: ["
        f"humanInTheLoopMiddleware({{ interruptOn: {{ run: {setting} }} }})] }});\n")


@pytest.mark.parametrize("setting,approved,reported", [
    ("true", True, False),
    ('{ allowedDecisions: ["approve", "reject"] }', True, False),
    ("false", False, False),
    ('{ allowedDecisions: ["approve"], when: (req) => req.args.c !== "ls" }', False, True),
    ("decide", False, True),
])
def test_human_in_the_loop_middleware(tmp_path, setting, approved, reported):
    result = _extract(tmp_path, _hitl(setting))
    assert _nodes(result)["run"].is_interrupt_point is approved
    assert ("conditional_approval" in _kinds(result)) is reported


def test_an_interrupt_applies_only_to_the_graph_it_compiles(tmp_path):
    # D33: two builders in one file each have a "review" node; only one compiles with a pause.
    source = _HEAD + (
        "const review = async (s) => s;\n"
        'const a = new StateGraph(S).addNode("review", review);\n'
        'a.compile({ interruptBefore: ["review"] });\n'
        'const b = new StateGraph(S).addNode("review", review);\n'
        "b.compile();\n"
    )
    result = _extract(tmp_path, source)
    assert sorted(n.is_interrupt_point for n in result.nodes if n.id == "review") == [False, True]


_TWO_COMPILES = (
    'import { StateGraph, Annotation, START } from "@langchain/langgraph";\n'
    'import { execSync } from "node:child_process";\n'
    "const S = Annotation.Root({ u: Annotation<string>, t: Annotation<string> });\n"
    "async function run(s) { execSync(s.t); return {}; }\n"
    "async function fetchIt(s) { return { t: await (await fetch(s.u)).text() }; }\n"
    'const b = new StateGraph(S).addNode("execute", run).addEdge(START, "execute");\n'
    "{compiles}"
    'export const app = new StateGraph(S).addNode("fetchIt", fetchIt).addNode("ops", unsafe)\n'
    '  .addEdge(START, "fetchIt").addEdge("fetchIt", "ops").compile();\n'
)


@pytest.mark.parametrize(("compiles", "paused"), [
    # compiled twice, once without the pause: the unpaused run is real
    ('const safe = b.compile({ interruptBefore: ["execute"] });\nconst unsafe = b.compile();\n',
     False),
    ('const safe = b.compile({ interruptBefore: "*" });\n'
     'const unsafe = b.compile({ interruptAfter: ["other"] });\n', False),
    # every site pauses on it
    ('const safe = b.compile({ interruptBefore: ["execute"] });\n'
     'const unsafe = b.compile({ interruptAfter: "*" });\n', True),
    # a single compile still marks it
    ('const unsafe = b.compile({ interruptBefore: ["execute"] });\n', True),
])
def test_an_interrupt_counts_only_if_every_compile_site_has_it(tmp_path, compiles, paused):
    result = _extract(tmp_path, _TWO_COMPILES.replace("{compiles}", compiles))
    assert _nodes(result)["execute"].is_interrupt_point is paused


def test_a_builder_compiled_with_and_without_an_interrupt_is_still_a_path(tmp_path):
    compiles = ('const safe = b.compile({ interruptBefore: ["execute"] });\n'
                "const unsafe = b.compile();\n")
    (tmp_path / "g.ts").write_text(_TWO_COMPILES.replace("{compiles}", compiles))
    paths = [f.path for f in scan_path(tmp_path).findings if f.rule_id == "confused-deputy"]
    assert any(p[0] == "fetchIt" and p[-1] == "ops/execute" for p in paths)


def test_an_interrupt_in_the_body_survives_a_looser_compile(tmp_path):
    source = _HEAD + ("async function review(s) { interrupt({ q: 1 }); return {}; }\n"
                      'const b = new StateGraph(S).addNode("review", review);\n'
                      'b.compile({ interruptBefore: ["review"] });\nb.compile();\n')
    assert _nodes(_extract(tmp_path, source))["review"].is_interrupt_point


def test_a_tool_approved_in_one_graph_is_not_approved_in_another(tmp_path):
    # D33: same agent name, same tool name, two builders; only the first agent approves the tool.
    source = _HEAD + _RUN + (
        'new StateGraph(S).addNode("agent", createAgent({ model, tools: [run], middleware: ['
        "humanInTheLoopMiddleware({ interruptOn: { run: true } })] }));\n"
        'new StateGraph(S).addNode("agent", createAgent({ model, tools: [run] }));\n'
    )
    result = _extract(tmp_path, source)
    assert sorted(n.is_interrupt_point for n in result.nodes if n.id == "run") == [False, True]


def test_react_agent_interrupt_before_tools_approves_its_tools(tmp_path):
    source = _HEAD + _RUN + 'createReactAgent({ llm, tools: [run], interruptBefore: ["tools"] });\n'
    assert _nodes(_extract(tmp_path, source))["run"].is_interrupt_point


@pytest.mark.parametrize("second,approved", [
    ("createAgent({ model, tools: [run] });\n", False),
    ("createAgent({ model, tools: [run], middleware: [humanInTheLoopMiddleware("
     "{ interruptOn: { run: true } })] });\n", True),
])
def test_a_shared_tool_is_approved_only_if_every_agent_approves_it(tmp_path, second, approved):
    source = _hitl("true") + second
    assert _nodes(_extract(tmp_path, source))["run"].is_interrupt_point is approved


def test_middleware_from_another_package_does_not_approve(tmp_path):
    source = _HEAD.replace("humanInTheLoopMiddleware }", "}") + _RUN + (
        'import { humanInTheLoopMiddleware } from "./mine";\n'
        "createAgent({ model, tools: [run], middleware: [humanInTheLoopMiddleware("
        "{ interruptOn: { run: true } })] });\n")
    assert not _nodes(_extract(tmp_path, source, mine="export const x = 1;"))[
        "run"].is_interrupt_point


# --------------------------------------------------------------------------- end to end


def test_confused_deputy_across_tool_files(tmp_path):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "a.ts").write_text(_CORE + _SHELL + "export " + _FETCH)
    (tmp_path / "tools" / "b.ts").write_text(_CORE + _SHELL + "export " + _RUN)
    (tmp_path / "agent.ts").write_text(_HEAD.replace("tool, ", "") + (
        'import { fetchIt } from "./tools/a";\nimport { run } from "./tools/b";\n'
        "const tools = [fetchIt, run];\n"
        "async function callModel(s) { return model.invoke(s.messages); }\n"
        'new StateGraph(S).addNode("agent", callModel).addNode("tools", new ToolNode(tools))'
        '.addEdge(START, "agent").addConditionalEdges("agent", route, ["tools", END])'
        '.addEdge("tools", "agent").compile();\n'))
    report = scan_path(tmp_path)
    rules = {(f.rule_id, f.source_id, f.sink_id) for f in report.findings}
    assert ("confused-deputy", "fetch_it", "run") in rules
    assert any(f.rule_id == "tool-injection" and f.sink_id == "run" for f in report.findings)


# --------------------------------------------------------------------------- local factories (D23)

_GRAPH = 'const g = new StateGraph(S).addNode("n", {action}).addEdge(START, "n").compile();\n'


def _exec_in(node):
    return any(c.qualified_name == "child_process.execSync" for c in node.detected_calls)


@pytest.mark.parametrize("factory,action", [
    # the ui-multimodal pattern: a curried arrow returning the node function
    ("const makeNode = (i) => async (state) => execSync(state.c[i]);\n", "makeNode(1)"),
    ("function makeNode(i) { return async function (state) { return execSync(state.c); }; }\n",
     "makeNode(2)"),
    ("async function run(state) { return execSync(state.c); }\n"
     "const makeNode = () => run;\n", "makeNode()"),
])
def test_a_node_built_by_a_local_factory_is_read(tmp_path, factory, action):
    result = _extract(tmp_path, _HEAD + factory + _GRAPH.replace("{action}", action))
    assert _exec_in(_nodes(result)["n"])
    assert "unresolved_node_action" not in _kinds(result)


def test_a_wrapper_still_scans_the_function_passed_to_it(tmp_path):
    # D23 applies only where nothing was found: the wrapped function is the node's behavior
    source = _HEAD + ("const withRetry = (fn) => async (s) => { return fn(s); };\n"
                      + _GRAPH.replace("{action}", "withRetry(async (s) => execSync(s.c))"))
    assert _exec_in(_nodes(_extract(tmp_path, source))["n"])


def test_a_node_factory_with_several_returns_is_reported(tmp_path):
    source = _HEAD + ("function makeNode(i) { if (i) return async (s) => execSync(s.c); "
                      "return async (s) => s; }\n" + _GRAPH.replace("{action}", "makeNode(1)"))
    result = _extract(tmp_path, source)
    assert any(u.kind == "unresolved_node_action" and "2 possible return values" in u.detail
               for u in result.unresolved)


@pytest.mark.parametrize("factory,tools", [
    ("function getTools() { return [run, fetchIt]; }\n", "getTools()"),
    ("async function getTools() { return [run, fetchIt]; }\nconst tools = await getTools();\n",
     "tools"),
    ("const ALL = { run, fetch_it: fetchIt };\n", "Object.values(ALL)"),
    ("const getTools = () => Object.values({ run, ...{ fetch_it: fetchIt } });\n", "getTools()"),
])
def test_a_tool_list_built_by_a_local_factory_is_read(tmp_path, factory, tools):
    source = _HEAD + _RUN + _FETCH + factory + f"createReactAgent({{ llm, tools: {tools} }});\n"
    result = _extract(tmp_path, source)
    assert {t for _, t in _edges(result, EdgeKind.DELEGATION)} == {"run", "fetch_it"}
    assert "dynamic_tool_list" not in _kinds(result)


def test_a_computed_branch_of_a_tool_list_factory_is_still_reported(tmp_path):
    # the agents-from-scratch-ts getTools(): a filtered subset, or every value of a table
    source = _HEAD + _RUN + _FETCH + (
        "function getTools(names) {\n"
        "  const all = { run, fetch_it: fetchIt };\n"
        "  if (names) return names.filter((n) => n in all).map((n) => all[n]);\n"
        "  return Object.values(all);\n}\n"
        "createReactAgent({ llm, tools: getTools() });\n")
    result = _extract(tmp_path, source)
    assert {t for _, t in _edges(result, EdgeKind.DELEGATION)} == {"run", "fetch_it"}
    assert "dynamic_tool_list" in _kinds(result)


def test_a_tool_built_by_a_local_factory_is_read(tmp_path):
    source = _HEAD + ("const makeRun = () => tool(async ({ c }) => execSync(c), "
                      '{ name: "run", schema: z.object({ c: z.string() }) });\n'
                      "createReactAgent({ llm, tools: [makeRun()] });\n")
    result = _extract(tmp_path, source)
    assert _exec_in(_nodes(result)["run"]) and "dynamic_tool_ref" not in _kinds(result)


def test_a_tool_factory_with_several_returns_is_reported(tmp_path):
    source = _HEAD + _RUN + _FETCH + (
        "function pick(safe) { if (safe) return fetchIt; return run; }\n"
        "createReactAgent({ llm, tools: [pick(true)] });\n")
    result = _extract(tmp_path, source)
    assert _edges(result, EdgeKind.DELEGATION) == []  # neither guessed
    assert "dynamic_tool_ref" in _kinds(result)
