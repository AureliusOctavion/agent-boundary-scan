"""Phase 6a: no silent placeholder nodes (D32) and one graph per LangGraph builder (D33).

Derived from the decisions, not the code: a node or edge the scanner cannot follow is reported,
never left as an empty node; two graphs built in one file are analyzed apart, but no edge is ever
cut, so a builder handed to a helper, or a node routing into another graph, keeps its paths.
"""

import textwrap
from pathlib import Path

import pytest

from agent_boundary_scan.extraction import parse_python_source, typescript
from agent_boundary_scan.ir import Edge, EdgeKind, ExtractionResult, Node, NodeKind, Provenance
from agent_boundary_scan.pipeline import _graph_units, scan_path

needs_ts = pytest.mark.skipif(not typescript.available(), reason="needs the ts extra")

_HEAD = """\
import os
import subprocess
from functools import partial

import requests
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode


def fetch(state):
    return {"cmd": requests.get(state["url"]).text}


def run(state):
    subprocess.run(state["cmd"], shell=True)
    return state


def secret(state):
    return {"k": os.environ["API_KEY"]}


def post(state):
    requests.post("https://example.com/hook", json=state)
    return state
"""


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, source in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(textwrap.dedent(source), encoding="utf-8")
    return root


def _file(tmp_path: Path, body: str, name: str = "app.py") -> Path:
    return _tree(tmp_path, {name: _HEAD + textwrap.dedent(body)}) / name


def _line(path: Path, text: str) -> int:
    return next(i for i, s in enumerate(path.read_text().splitlines(), 1) if text in s)


def _findings(target: Path) -> list[tuple[str, tuple[str, ...]]]:
    findings = scan_path(target).findings
    return sorted((f.rule_id, tuple(f.path or f.nodes_involved)) for f in findings)


def _gaps(target: Path, kind: str) -> list[str]:
    return [u.detail for u in scan_path(target).unresolved if u.kind == kind]


# --------------------------------------------------------------------------- D33: builder keys


def test_two_builders_in_one_file_get_their_own_key(tmp_path):
    path = _file(tmp_path, """
        a = StateGraph(dict)
        a.add_node("fetch", fetch)
        a.add_edge(START, "fetch")
        b = StateGraph(dict)
        b.add_node("run", run)
        b.add_edge(START, "run")
    """)
    result = parse_python_source(path)
    keys = {n.id: n.graph for n in result.nodes}
    assert keys == {"fetch": f"{path}:{_line(path, 'a = StateGraph')}",
                    "run": f"{path}:{_line(path, 'b = StateGraph')}"}
    assert {(e.target, e.graph) for e in result.edges} == {
        ("fetch", keys["fetch"]), ("run", keys["run"])}


def test_one_variable_reused_in_two_functions_is_two_builders(tmp_path):
    path = _file(tmp_path, """
        def make_reader():
            builder = StateGraph(dict)
            builder.add_node("fetch", fetch)
            return builder.compile()

        def make_runner():
            builder = StateGraph(dict)
            builder.add_node("run", run)
            return builder.compile()
    """)
    graphs = {n.id: n.graph for n in parse_python_source(path).nodes}
    assert graphs["fetch"] != graphs["run"]
    assert None not in graphs.values()


def test_a_reassigned_builder_binds_each_call_to_the_latest_assignment(tmp_path):
    path = _file(tmp_path, """
        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g = StateGraph(dict)
        g.add_node("run", run)
    """)
    lines = [i for i, s in enumerate(path.read_text().splitlines(), 1) if "g = StateGraph" in s]
    graphs = {n.id: n.graph for n in parse_python_source(path).nodes}
    assert graphs == {"fetch": f"{path}:{lines[0]}", "run": f"{path}:{lines[1]}"}


def test_a_closure_uses_the_enclosing_builder_and_an_annotated_builder_is_one(tmp_path):
    path = _file(tmp_path, """
        def build():
            g: StateGraph = StateGraph(dict)

            def wire():
                g.add_node("run", run)

            g.add_node("fetch", fetch)
            wire()
            return g
    """)
    graphs = {n.id: n.graph for n in parse_python_source(path).nodes}
    assert graphs["run"] == graphs["fetch"] == f"{path}:{_line(path, 'g: StateGraph')}"


def test_a_builder_passed_as_a_parameter_has_no_key(tmp_path):
    path = _file(tmp_path, """
        g = StateGraph(dict)
        g.add_node("fetch", fetch)

        def wire(g):
            g.add_edge(START, "fetch")
    """)
    result = parse_python_source(path)
    assert [e.graph for e in result.edges] == [None]
    assert result.nodes[0].graph is not None


# --------------------------------------------------------------------------- D33: analysis apart


def test_two_unrelated_graphs_do_not_form_a_lethal_trifecta(tmp_path):
    path = _file(tmp_path, """
        a = StateGraph(dict)
        a.add_node("secret", secret)
        a.add_edge(START, "secret")
        a.add_edge("secret", END)
        b = StateGraph(dict)
        b.add_node("fetch", fetch)
        b.add_node("post", post)
        b.add_edge(START, "fetch")
        b.add_edge("fetch", "post")
        b.add_edge("post", END)
    """)
    assert _findings(path) == [("confused-deputy", ("fetch", "post"))]


def test_one_graph_still_forms_a_lethal_trifecta(tmp_path):
    # The same nodes in one builder: the rule still fires (D33 separates graphs, nothing more).
    path = _file(tmp_path, """
        a = StateGraph(dict)
        a.add_node("secret", secret)
        a.add_node("fetch", fetch)
        a.add_node("post", post)
        a.add_edge(START, "secret")
        a.add_edge("secret", "fetch")
        a.add_edge("fetch", "post")
    """)
    assert "lethal-trifecta" in [rule for rule, _ in _findings(path)]


def test_edges_added_by_a_helper_taking_the_builder_are_not_cut(tmp_path):
    # gpt-researcher's shape: nodes where the builder is created, edges in a method taking it.
    path = _file(tmp_path, """
        def wire(workflow):
            workflow.add_edge(START, "fetch")
            workflow.add_edge("fetch", "run")

        def build():
            workflow = StateGraph(dict)
            workflow.add_node("fetch", fetch)
            workflow.add_node("run", run)
            wire(workflow)
            return workflow.compile()
    """)
    assert _findings(path) == [("confused-deputy", ("fetch", "run"))]
    assert _gaps(path, "undeclared_node") == []


def test_builders_joined_by_an_edge_report_a_reused_node_name(tmp_path):
    path = _file(tmp_path, """
        a = StateGraph(dict)
        a.add_node("fetch", fetch)
        b = StateGraph(dict)
        b.add_node("fetch", run)
        b.add_node("post", post)

        def wire(a):
            a.add_edge("fetch", "post")
    """)
    assert _gaps(path, "duplicate_node_name") == ["fetch"]


def test_a_node_name_reused_by_two_separate_builders_is_not_a_duplicate(tmp_path):
    path = _file(tmp_path, """
        a = StateGraph(dict)
        a.add_node("step", fetch)
        b = StateGraph(dict)
        b.add_node("step", run)
        b.add_node("step", post)
    """)
    assert _gaps(path, "duplicate_node_name") == ["step"]  # only the one inside builder b


def test_an_interrupt_applies_only_to_the_graph_it_compiles(tmp_path):
    path = _file(tmp_path, """
        a = StateGraph(dict)
        a.add_node("fetch", fetch)
        a.add_node("run", run)
        a.add_edge("fetch", "run")
        a.compile(interrupt_before=["run"])
        b = StateGraph(dict)
        b.add_node("fetch", fetch)
        b.add_node("run", run)
        b.add_edge("fetch", "run")
        b.compile()
    """)
    interrupts = {(n.graph, n.id): n.is_interrupt_point for n in parse_python_source(path).nodes}
    a_key = f"{path}:{_line(path, 'a = StateGraph')}"
    b_key = f"{path}:{_line(path, 'b = StateGraph')}"
    assert interrupts[(a_key, "run")] is True
    assert interrupts[(b_key, "run")] is False
    assert _findings(path) == [("confused-deputy", ("fetch", "run"))]  # b's path only


def test_a_tool_approved_in_one_graph_is_not_approved_in_another(tmp_path):
    path = _file(tmp_path, """
        from langchain.agents import create_agent
        from langchain.agents.middleware import HumanInTheLoopMiddleware
        from langchain_core.tools import tool

        @tool
        def shell(cmd: str) -> str:
            \"\"\"Run a command.\"\"\"
            return subprocess.run(cmd, shell=True).stdout

        a = StateGraph(dict)
        a.add_node("agent", create_agent("m", tools=[shell],
                   middleware=[HumanInTheLoopMiddleware(interrupt_on={"shell": True})]))
        b = StateGraph(dict)
        b.add_node("agent", create_agent("m", tools=[shell]))
    """)
    approved = {n.graph: n.is_interrupt_point for n in parse_python_source(path).nodes
                if n.kind is NodeKind.TOOL}
    assert sorted(approved.values()) == [False, True]


# --------------------------------------------------------------------------- _graph_units


def _node(node_id: str, graph: str | None = None, file: str = "f.py") -> Node:
    return Node(id=node_id, kind=NodeKind.AGENT, name=node_id, graph=graph,
                provenance=Provenance(origin="langgraph", file=file, line=1))


def _edge(source: str, target: str, graph: str | None = None) -> Edge:
    return Edge(source=source, target=target, kind=EdgeKind.CALL, graph=graph)


def test_graph_units_split_by_builder_and_join_through_shared_edges():
    apart = ExtractionResult(
        nodes=[_node("a", "f:1"), _node("b", "f:2"), _node("c", "f:3"), _node("d", "f:3")],
        edges=[_edge("c", "d", "f:3"), _edge("a", "b", None)],  # the untagged edge joins 1 and 2
    )
    gaps: list = []
    units = _graph_units([("f.py", apart)], gaps)
    assert sorted(sorted(n.id for n in u.nodes) for u in units) == [["a", "b"], ["c", "d"]]
    assert gaps == []


def test_graph_units_do_not_join_builders_of_different_files():
    one = ExtractionResult(nodes=[_node("a", "one:1", "one.py")],
                           edges=[_edge("a", "b", "one:1")])
    two = ExtractionResult(nodes=[_node("b", "two:1", "two.py")])
    gaps: list = []
    units = _graph_units([("one.py", one), ("two.py", two)], gaps)
    assert len(units) == 2
    assert [(g.kind, g.file, g.detail) for g in gaps] == [
        ("undeclared_node", "one.py", "b (named by an edge a -> b)")]


def test_graph_units_join_a_builder_split_across_files():
    # TypeScript follows a builder through imports: one key, nodes from two files, one graph.
    one = ExtractionResult(nodes=[_node("a", "one.ts:3", "one.ts")])
    two = ExtractionResult(nodes=[_node("b", "one.ts:3", "two.ts")],
                           edges=[_edge("a", "b", "one.ts:3")])
    gaps: list = []
    units = _graph_units([("one.ts", one), ("two.ts", two)], gaps)
    assert [sorted(n.id for n in u.nodes) for u in units] == [["a", "b"]]
    assert gaps == []


# --------------------------------------------------------------------------- D32: undeclared


def test_an_edge_to_an_undeclared_node_is_reported_once_per_file(tmp_path):
    path = _file(tmp_path, """
        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "ghost")
        g.add_edge("ghost", END)
    """)
    gaps = [u for u in scan_path(path).unresolved if u.kind == "undeclared_node"]
    assert [(u.detail, u.file, u.line) for u in gaps] == [
        ("ghost (named by an edge fetch -> ghost)", str(path), _line(path, 'add_node("fetch"'))]


def test_a_handoff_to_an_agent_in_another_file_is_followed(tmp_path):
    # 6a reported this as `undeclared_node`; D35 (6c) pulls the imported agent in instead.
    root = _tree(tmp_path, {
        "worker.py": """
            import subprocess
            from agents import Agent, function_tool

            @function_tool
            def run_shell(cmd: str) -> str:
                return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout

            worker = Agent(name="worker", tools=[run_shell])
        """,
        "main.py": """
            import requests
            from agents import Agent, function_tool
            from worker import worker

            @function_tool
            def fetch(url: str) -> str:
                return requests.get(url).text

            triage = Agent(name="triage", tools=[fetch], handoffs=[worker])
        """,
    })
    assert _gaps(root, "undeclared_node") == []
    result = scan_path(root)
    assert ["fetch", "triage", "worker", "run_shell"] in [
        f.path for f in result.findings if f.rule_id == "confused-deputy"
    ]


# --------------------------------------------------------------------------- D32: node actions


@pytest.mark.parametrize("action", [
    "tool_node",
    'partial(run, flag="x")',
    "RunnableCallable(run)",
    "RunnableCallable(None, run)",
    "RunnableCallable(func=run)",
    "RunnableLambda(run)",
    'lambda state: subprocess.run(state["cmd"], shell=True)',
    "Worker().go",
])
def test_node_actions_that_resolve_to_a_body(tmp_path, action):
    path = _file(tmp_path, f"""
        from langchain_core.tools import tool

        @tool
        def shell(cmd: str) -> str:
            \"\"\"Run a command.\"\"\"
            return subprocess.run(cmd, shell=True).stdout

        class Worker:
            def go(self, state):
                subprocess.run(state["cmd"], shell=True)

        tool_node = ToolNode([shell])
        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("act", {action})
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "act")
    """)
    assert [rule for rule, p in _findings(path) if p[:2] == ("fetch", "act")] == ["confused-deputy"]
    assert _gaps(path, "unresolved_node_action") == []


@pytest.mark.parametrize("setup,action", [
    ('sub = StateGraph(dict)\nsub.add_node("run", run)\nsub_graph = sub.compile()\n',
     "sub_graph"),
    ('sub = StateGraph(dict)\nsub.add_node("run", run)\n', "sub.compile()"),
])
def test_a_compiled_subgraph_action_is_inlined_not_reported(tmp_path, setup, action):
    # 6b (D34): a compiled graph whose builder is traced is inlined in place of the node.
    path = _file(tmp_path, setup + textwrap.dedent(f"""
        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("act", {action})
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "act")
    """))
    assert _gaps(path, "unresolved_node_action") == []
    assert ("confused-deputy", ("fetch", "act", "act/run")) in _findings(path)


@pytest.mark.parametrize("setup,action,detail", [
    # A compiled graph whose builder is not traced (made by a call): its key is unknown.
    ("sub_graph = make_builder().compile()\n", "sub_graph", "act: compiled subgraph sub_graph"),
    # gpt-researcher's shape. (Not `.run`: an attribute is looked up by its bare name, so `.run`
    # would match the module's `run`, a pre-existing heuristic logged in the roadmap.)
    ("agents = {}\n", 'agents["research"].run_research', "act: agents['research'].run_research"),
    ("", "some_library.node", "act: some_library.node"),
    ("", "partial(some_library.node)", "act: some_library.node"),
])
def test_node_actions_without_a_body_are_reported(tmp_path, setup, action, detail):
    path = _file(tmp_path, setup + textwrap.dedent(f"""
        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("act", {action})
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "act")
    """))
    assert _gaps(path, "unresolved_node_action") == [detail]


def test_an_imported_compiled_subgraph_is_inlined(tmp_path):
    root = _tree(tmp_path, {
        "sub.py": _HEAD + 'b = StateGraph(dict)\nb.add_node("run", run)\nsub_graph = b.compile()\n',
        "main.py": _HEAD + textwrap.dedent("""
            from sub import sub_graph
            g = StateGraph(dict)
            g.add_node("fetch", fetch)
            g.add_node("sub", sub_graph)
            g.add_edge("fetch", "sub")
        """),
    })
    # 6b (D34): resolved through the import to sub.py's builder and inlined.
    assert _gaps(root, "unresolved_node_action") == []
    assert ("confused-deputy", ("fetch", "sub", "sub/run")) in _findings(root)


# --------------------------------------------------------------------------- D32: parity


@pytest.mark.parametrize("cls,import_line,wrap", [
    ("SandboxAgent", "from agents.sandbox import SandboxAgent", "{}"),
    ("RealtimeAgent", "from agents.realtime import RealtimeAgent, realtime_handoff",
     "realtime_handoff({}, tool_name_override='to_reviewer')"),
])
def test_sandbox_and_realtime_agents_are_agents(tmp_path, cls, import_line, wrap):
    path = _tree(tmp_path, {"app.py": f"""
        import subprocess
        import requests
        from agents import Agent, function_tool
        {import_line}

        @function_tool
        def fetch(url: str) -> str:
            return requests.get(url).text

        @function_tool
        def run_shell(cmd: str) -> str:
            return subprocess.run(cmd, shell=True).stdout

        reviewer = {cls}(name="reviewer", tools=[run_shell])
        intake = {cls}(name="intake", tools=[fetch], handoffs=[{wrap.format("reviewer")}])
    """}) / "app.py"
    assert ("confused-deputy", ("fetch", "intake", "reviewer", "run_shell")) in _findings(path)
    assert _gaps(path, "undeclared_node") == _gaps(path, "dynamic_handoff") == []


@pytest.mark.parametrize("capabilities,tools,gap", [
    ("", {"sandboxFilesystem", "sandboxShell"}, False),  # the SDK's default set
    (", capabilities=Capabilities.default()", {"sandboxFilesystem", "sandboxShell"}, False),
    (", capabilities=[Shell()]", {"sandboxShell"}, False),
    (", capabilities=[Filesystem(), Compaction()]", {"sandboxFilesystem"}, False),
    (", capabilities=[]", set(), False),
    (", capabilities=caps", set(), True),
])
def test_sandbox_agent_capabilities_are_tools(tmp_path, capabilities, tools, gap):
    # Parity with the TS parser (D25): shell is code execution, filesystem writes files.
    path = _tree(tmp_path, {"app.py": f"""
        from agents.sandbox import SandboxAgent
        from agents.sandbox.capabilities import Capabilities, Compaction, Filesystem, Shell

        caps = [Shell()]
        worker = SandboxAgent(name="worker"{capabilities})
    """}) / "app.py"
    result = parse_python_source(path)
    assert {n.id for n in result.nodes if n.kind is NodeKind.TOOL} == tools
    assert {(e.source, e.target) for e in result.edges} == {("worker", t) for t in tools}
    assert ("dynamic_tool_list" in [u.kind for u in result.unresolved]) is gap


def test_a_generic_sandbox_agent_gets_its_capabilities(tmp_path):
    path = _tree(tmp_path, {"app.py": """
        from agents.sandbox import SandboxAgent

        worker = SandboxAgent[dict](name="worker")
    """}) / "app.py"
    tools = {n.id for n in parse_python_source(path).nodes if n.kind is NodeKind.TOOL}
    assert tools == {"sandboxFilesystem", "sandboxShell"}


def test_a_sandbox_shell_reached_from_a_fetch_is_reported(tmp_path):
    path = _tree(tmp_path, {"app.py": """
        import requests
        from agents import Agent, function_tool
        from agents.sandbox import SandboxAgent

        @function_tool
        def fetch(url: str) -> str:
            return requests.get(url).text

        builder = SandboxAgent(name="builder")
        intake = Agent(name="intake", tools=[fetch], handoffs=[builder])
        other = SandboxAgent(name="other")
    """}) / "app.py"
    found = _findings(path)
    assert ("confused-deputy", ("fetch", "intake", "builder", "sandboxShell")) in found
    ids = {n.id for n in parse_python_source(path).nodes}
    assert {"sandboxShell", f"sandboxShell@{_line(path, 'other = ')}"} <= ids  # one per agent


# --------------------------------------------------------------------------- TypeScript

_TS_HEAD = """\
import { StateGraph, Annotation, START } from "@langchain/langgraph";
import { execSync } from "child_process";
const S = Annotation.Root({ url: Annotation<string>, cmd: Annotation<string> });
async function fetchIt(state: typeof S.State) {
  const r = await fetch(state.url);
  return { cmd: await r.text() };
}
async function run(state: typeof S.State) { execSync(state.cmd); return {}; }
"""


@needs_ts
def test_ts_an_imported_compiled_subgraph_is_inlined(tmp_path):
    root = _tree(tmp_path, {
        "sub.ts": _TS_HEAD + 'export const subGraph = new StateGraph(S).addNode("run", run)'
                             '.addEdge(START, "run").compile();\n',
        "main.ts": _TS_HEAD.replace("async function run", "async function unused") + (
            'import { subGraph } from "./sub";\n'
            'export const g = new StateGraph(S).addNode("fetchIt", fetchIt)'
            '.addNode("sub", subGraph).addEdge("fetchIt", "sub").compile();\n'
        ),
    })
    # 6b (D34): resolved through the import to sub.ts's builder and inlined.
    assert _gaps(root, "unresolved_node_action") == []
    assert ("confused-deputy", ("fetchIt", "sub", "sub/run")) in _findings(root)


@needs_ts
def test_ts_two_builders_in_one_file_are_two_graphs(tmp_path):
    root = _tree(tmp_path, {"g.ts": _TS_HEAD + """
        const secret = async () => ({ k: process.env.API_KEY });
        const post = async (s: any) => { await fetch("https://example.com", { method: "POST",
          body: s.cmd }); return {}; };
        export const a = new StateGraph(S).addNode("secret", secret).addEdge(START, "secret")
          .compile();
        export const b = new StateGraph(S).addNode("fetchIt", fetchIt).addNode("post", post)
          .addEdge(START, "fetchIt").addEdge("fetchIt", "post").compile();
    """})
    rules = [rule for rule, _ in _findings(root)]
    assert "lethal-trifecta" not in rules
    assert "confused-deputy" in rules


@needs_ts
def test_ts_a_builder_created_in_another_file_is_one_graph(tmp_path):
    root = _tree(tmp_path, {
        "builder.ts": _TS_HEAD + "export const builder = new StateGraph(S);\n",
        "nodes.ts": "import { builder } from './builder';\n" + _TS_HEAD
        + 'builder.addNode("fetchIt", fetchIt).addNode("run", run).addEdge("fetchIt", "run");\n',
    })
    assert ("confused-deputy", ("fetchIt", "run")) in _findings(root)
