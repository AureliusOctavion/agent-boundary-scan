"""Phase 6b: LangGraph subgraph inlining (D34) and namespaced-id collisions (D36).

Acceptance tests written from the spec and from LangGraph's semantics, not from the code: a
compiled graph used as a node runs its own nodes in place of that node, and a node body that calls
`graph.invoke(...)` delegates to that graph. So a path from a parent's untrusted source into a
subgraph's privileged sink is a real confused-deputy path, named with namespaced ids
(`container/inner`). What the scanner cannot follow stays a reported gap, never a silent drop.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from agent_boundary_scan.extraction import typescript
from agent_boundary_scan.pipeline import scan_path

needs_ts = pytest.mark.skipif(not typescript.available(), reason="needs the ts extra")

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
_VULN = _FIXTURES / "vulnerable"
_SAFE = _FIXTURES / "safe"

_HEAD = """\
import subprocess

import requests
from langgraph.graph import END, START, StateGraph


def fetch(state):
    return {"cmd": requests.get(state["url"]).text}


def plan(state):
    return {"cmd": state["cmd"].strip()}


def run(state):
    subprocess.run(state["cmd"], shell=True)
    return state


def summarize(state):
    return {"summary": state["cmd"][:80]}
"""

_TS_HEAD = """\
import { StateGraph, Annotation, START, END } from "@langchain/langgraph";
import { execSync } from "child_process";
export const S = Annotation.Root({ url: Annotation<string>, cmd: Annotation<string> });
async function fetchIt(state: typeof S.State) {
  const r = await fetch(state.url);
  return { cmd: await r.text() };
}
async function run(state: typeof S.State) { execSync(state.cmd); return {}; }
"""


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, source in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(textwrap.dedent(source), encoding="utf-8")
    return root


def _file(tmp_path: Path, body: str, name: str = "app.py") -> Path:
    return _tree(tmp_path, {name: _HEAD + textwrap.dedent(body)}) / name


def _findings(target: Path) -> list[tuple[str, tuple[str, ...]]]:
    findings = scan_path(target).findings
    return sorted((f.rule_id, tuple(f.path or f.nodes_involved)) for f in findings)


def _paths(target: Path, rule: str = "confused-deputy") -> list[tuple[str, ...]]:
    return [p for r, p in _findings(target) if r == rule]


def _gaps(target: Path, kind: str = "unresolved_node_action") -> list[str]:
    return [u.detail for u in scan_path(target).unresolved if u.kind == kind]


# --------------------------------------------------------------------------- paths (fixtures)


def test_a_parent_source_reaches_a_sink_inside_a_same_file_subgraph():
    path = _VULN / "langgraph_subgraph.py"
    assert ("fetch_ticket", "remediate", "remediate/plan", "remediate/execute") in _paths(path)


def test_an_imported_subgraph_is_inlined_python():
    root = _VULN / "langgraph_subgraph_imported"
    assert ("fetch_ticket", "ops", "ops/plan", "ops/execute") in _paths(root)


@needs_ts
def test_an_imported_subgraph_is_inlined_typescript():
    root = _VULN / "langgraph_subgraph_ts"
    assert ("fetchTicket", "ops", "ops/plan", "ops/execute") in _paths(root)


def test_a_node_body_invoking_a_subgraph_delegates_to_it():
    # The invoking node stays; the subgraph's nodes hang off it with its id as their prefix.
    paths = _paths(_VULN / "langgraph_subgraph_invoke.py")
    assert any(
        p[0] == "fetch_ticket" and "delegate" in p and p[-1] == "delegate/execute" for p in paths
    ), paths


@pytest.mark.parametrize("call", ["invoke", "ainvoke", "stream", "astream", "batch", "abatch"])
def test_every_python_run_method_is_a_body_invocation(tmp_path, call):
    path = _file(tmp_path, f"""
        inner = StateGraph(dict)
        inner.add_node("run", run)
        inner.add_edge(START, "run")
        inner_graph = inner.compile()

        def worker(state):
            return inner_graph.{call}(state)

        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("worker", worker)
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "worker")
    """)
    assert any(p[0] == "fetch" and p[-1] == "worker/run" for p in _paths(path)), _paths(path)


@needs_ts
@pytest.mark.parametrize("call", ["invoke", "stream", "streamEvents", "batch"])
def test_ts_a_node_body_invoking_a_subgraph_delegates_to_it(tmp_path, call):
    root = _tree(tmp_path, {
        "sub.ts": _TS_HEAD + 'export const subGraph = new StateGraph(S).addNode("run", run)'
                             '.addEdge(START, "run").compile();\n',
        "main.ts": _TS_HEAD.replace("async function run", "async function unused")
        .replace("export const S", "const S") + (
            'import { subGraph } from "./sub";\n'
            "async function worker(state: typeof S.State) {\n"
            f"  await subGraph.{call}(state);\n"
            "  return {};\n"
            "}\n"
            'export const g = new StateGraph(S).addNode("fetchIt", fetchIt)'
            '.addNode("worker", worker).addEdge(START, "fetchIt")'
            '.addEdge("fetchIt", "worker").compile();\n'
        ),
    })
    paths = _paths(root)
    assert any(p[0] == "fetchIt" and p[-1] == "worker/run" for p in paths), paths


def test_an_inline_compile_as_a_node_action_is_inlined(tmp_path):
    path = _file(tmp_path, """
        sub = StateGraph(dict)
        sub.add_node("run", run)
        sub.add_edge(START, "run")

        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("act", sub.compile())
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "act")
    """)
    assert ("fetch", "act", "act/run") in _paths(path)
    assert _gaps(path) == []


# --------------------------------------------------------------------------- nesting


def test_a_subgraph_inside_a_subgraph_gets_ids_a_b_c(tmp_path):
    path = _file(tmp_path, """
        inner = StateGraph(dict)
        inner.add_node("run", run)
        inner.add_edge(START, "run")
        inner_graph = inner.compile()

        middle = StateGraph(dict)
        middle.add_node("b", inner_graph)
        middle.add_edge(START, "b")
        middle_graph = middle.compile()

        outer = StateGraph(dict)
        outer.add_node("fetch", fetch)
        outer.add_node("a", middle_graph)
        outer.add_edge(START, "fetch")
        outer.add_edge("fetch", "a")
        outer.add_edge("a", END)
    """)
    assert ("fetch", "a", "a/b", "a/b/run") in _paths(path)
    assert _gaps(path) == []


def test_nesting_past_the_depth_limit_is_a_gap_not_a_crash(tmp_path):
    levels = 12  # comfortably past _MAX_SUBGRAPH_DEPTH = 8
    body = 'g0 = StateGraph(dict)\ng0.add_node("run", run)\ng0.add_edge(START, "run")\n'
    for i in range(1, levels):
        body += (f"g{i} = StateGraph(dict)\n"
                 f'g{i}.add_node("n{i}", g{i - 1}.compile())\n'
                 f'g{i}.add_edge(START, "n{i}")\n')
    body += ('top = StateGraph(dict)\ntop.add_node("fetch", fetch)\n'
             f'top.add_node("n{levels}", g{levels - 1}.compile())\n'
             f'top.add_edge(START, "fetch")\ntop.add_edge("fetch", "n{levels}")\n')
    path = _file(tmp_path, body)
    gaps = _gaps(path)
    assert any("subgraph nesting deeper than 8" in g for g in gaps), gaps


# --------------------------------------------------------------------------- no artificial cycle


def test_a_plain_chain_into_a_subgraph_is_not_a_cycle(tmp_path):
    path = _file(tmp_path, """
        sub = StateGraph(dict)
        sub.add_node("plan", plan)
        sub.add_node("run", run)
        sub.add_edge(START, "plan")
        sub.add_edge("plan", "run")
        sub.add_edge("run", END)
        sub_graph = sub.compile()

        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("work", sub_graph)
        g.add_node("summarize", summarize)
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "work")
        g.add_edge("work", "summarize")
        g.add_edge("summarize", END)
    """)
    found = _findings(path)
    assert "cyclic-delegation" not in [rule for rule, _ in found], found
    assert ("confused-deputy", ("fetch", "work", "work/plan", "work/run")) in found


@pytest.mark.parametrize("fixture", ["langgraph_subgraph.py", "langgraph_subgraph_invoke.py",
                                     "langgraph_subgraph_imported"])
def test_the_subgraph_fixtures_report_no_cycle(fixture):
    # A body invocation adds DELEGATION in and DATA_FLOW back: not a delegation cycle either.
    assert "cyclic-delegation" not in [rule for rule, _ in _findings(_VULN / fixture)]


# --------------------------------------------------------------------------- gaps


def test_a_graph_adding_itself_is_a_recursive_subgraph_gap(tmp_path):
    path = _file(tmp_path, """
        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("again", g.compile())
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "again")
    """)
    result = scan_path(path)  # must not raise or loop
    gaps = [u.detail for u in result.unresolved if u.kind == "unresolved_node_action"]
    assert any("recursive subgraph" in g for g in gaps), gaps


def test_two_graphs_adding_each_other_is_a_recursive_subgraph_gap(tmp_path):
    path = _file(tmp_path, """
        a = StateGraph(dict)
        b = StateGraph(dict)
        a.add_node("fetch", fetch)
        a.add_node("to_b", b.compile())
        a.add_edge(START, "fetch")
        a.add_edge("fetch", "to_b")
        b.add_node("run", run)
        b.add_node("to_a", a.compile())
        b.add_edge(START, "run")
        b.add_edge("run", "to_a")
    """)
    gaps = _gaps(path)
    assert any("recursive subgraph" in g for g in gaps), gaps


def test_mutually_recursive_subgraphs_across_files_are_a_gap(tmp_path):
    root = _tree(tmp_path, {
        "one.py": _HEAD + textwrap.dedent("""
            import two
            a = StateGraph(dict)
            a.add_node("fetch", fetch)
            a.add_node("to_b", two.b_graph)
            a.add_edge(START, "fetch")
            a.add_edge("fetch", "to_b")
            a_graph = a.compile()
        """),
        "two.py": _HEAD + textwrap.dedent("""
            import one
            b = StateGraph(dict)
            b.add_node("run", run)
            b.add_node("to_a", one.a_graph)
            b.add_edge(START, "run")
            b.add_edge("run", "to_a")
            b_graph = b.compile()
        """),
    })
    result = scan_path(root)  # must terminate
    gaps = [u.detail for u in result.unresolved if u.kind == "unresolved_node_action"]
    # Either the parser follows `module.attr` (then the guard reports recursion) or it does not
    # (then the 6a gap stays). Both are reported; neither is silent.
    assert any(g.startswith(("to_b", "to_a")) or "/to_" in g for g in gaps), gaps


def test_a_builder_passed_as_a_parameter_keeps_the_gap(tmp_path):
    path = _file(tmp_path, """
        def build(sub_builder):
            g = StateGraph(dict)
            g.add_node("fetch", fetch)
            g.add_node("act", sub_builder.compile())
            g.add_edge(START, "fetch")
            g.add_edge("fetch", "act")
            return g.compile()
    """)
    gaps = _gaps(path)
    assert any(g.startswith("act:") for g in gaps), gaps


def test_a_graph_from_an_unscanned_package_keeps_the_gap(tmp_path):
    root = _tree(tmp_path, {"main.py": _HEAD + textwrap.dedent("""
        from vendor_graphs.research import research_graph

        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("research", research_graph)
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "research")
    """)})
    gaps = _gaps(root)
    assert any(g.startswith("research:") for g in gaps), gaps


def test_a_subgraph_in_a_skipped_test_file_is_reported(tmp_path):
    # Directory scans skip test code, so the subgraph's content is not in the scan.
    root = _tree(tmp_path, {
        "tests/test_graphs.py": _HEAD + 'sub = StateGraph(dict)\nsub.add_node("run", run)\n'
                                        "sub_graph = sub.compile()\n",
        "main.py": _HEAD + textwrap.dedent("""
            from tests.test_graphs import sub_graph

            g = StateGraph(dict)
            g.add_node("fetch", fetch)
            g.add_node("act", sub_graph)
            g.add_edge(START, "fetch")
            g.add_edge("fetch", "act")
        """),
    })
    gaps = _gaps(root)
    assert any(g.startswith("act:") for g in gaps), gaps


def test_a_python_invocation_of_an_unknown_compiled_graph_is_a_gap(tmp_path):
    path = _file(tmp_path, """
        def worker(state, sub_builder):
            return sub_builder.compile().invoke(state)

        g = StateGraph(dict)
        g.add_node("fetch", fetch)
        g.add_node("worker", worker)
        g.add_edge(START, "fetch")
        g.add_edge("fetch", "worker")
    """)
    gaps = _gaps(path)
    assert any(g.startswith("worker: invokes compiled subgraph") for g in gaps), gaps


@pytest.mark.parametrize("target", [
    "langgraph_subgraph.py",
    "langgraph_subgraph_invoke.py",
    "langgraph_subgraph_imported",
])
def test_a_resolved_subgraph_leaves_no_unresolved_node_action(target):
    assert _gaps(_VULN / target) == []


@needs_ts
def test_ts_a_resolved_subgraph_leaves_no_unresolved_node_action():
    assert _gaps(_VULN / "langgraph_subgraph_ts") == []


# --------------------------------------------------------------------------- no duplicates


def test_findings_inside_an_inlined_subgraph_are_reported_once(tmp_path):
    # The subgraph has its own source and sink. Inlined, it is reported under the container's
    # prefix only; its standalone analysis would repeat the same finding with bare ids.
    path = _file(tmp_path, """
        sub = StateGraph(dict)
        sub.add_node("fetch", fetch)
        sub.add_node("run", run)
        sub.add_edge(START, "fetch")
        sub.add_edge("fetch", "run")
        sub.add_edge("run", END)
        sub_graph = sub.compile()

        g = StateGraph(dict)
        g.add_node("summarize", summarize)
        g.add_node("inner", sub_graph)
        g.add_edge(START, "inner")
        g.add_edge("inner", "summarize")
    """)
    paths = _paths(path)
    assert ("inner/fetch", "inner/run") in paths
    assert ("fetch", "run") not in paths
    assert all(n.startswith("inner/") or n == "summarize" for p in paths for n in p), paths


def test_fixture_findings_use_only_namespaced_ids():
    for p in _paths(_VULN / "langgraph_subgraph.py"):
        assert not {"plan", "execute"} & set(p), p


# --------------------------------------------------------------------------- approval boundary


def test_an_interrupt_inside_the_subgraph_is_still_a_boundary():
    safe = _SAFE / "langgraph_subgraph_approved.py"
    assert _paths(safe) == []
    # ...and that is because the subgraph was inlined and its interrupt honoured, not because it
    # was never followed: the approved fixture has no unresolved subgraph either.
    assert _gaps(safe) == []
    # The same shape without the interrupt is flagged (the vulnerable twin).
    assert _paths(_VULN / "langgraph_subgraph.py") != []


# --------------------------------------------------------------------------- D36: collisions


def test_a_colliding_namespaced_id_gets_the_subgraph_file_suffix(tmp_path):
    # The parent already has a node literally named "research/execute" (LangGraph allows '/'), and
    # inlining the "research" container would create the same id. The inlined copy takes the
    # suffix `@<subgraph file relative to the scan root>`.
    root = _tree(tmp_path, {
        "agents/__init__.py": "",
        "agents/research.py": _HEAD + textwrap.dedent("""
            r = StateGraph(dict)
            r.add_node("execute", run)
            r.add_edge(START, "execute")
            r.add_edge("execute", END)
            research_graph = r.compile()
        """),
        "main.py": _HEAD + textwrap.dedent("""
            from agents.research import research_graph

            g = StateGraph(dict)
            g.add_node("fetch", fetch)
            g.add_node("research", research_graph)
            g.add_node("research/execute", summarize)
            g.add_edge(START, "fetch")
            g.add_edge("fetch", "research")
            g.add_edge("research", "research/execute")
            g.add_edge("research/execute", END)
        """),
    })
    paths = _paths(root)
    assert ("fetch", "research", "research/execute@agents/research.py") in paths, paths
    # The parent's own benign node keeps its plain id and is not reported as the sink.
    assert all(p[-1] != "research/execute" for p in paths), paths


# --------------------------------------------------------------------------- determinism


def _cli_json(target: Path, seed: str) -> str:
    src = str(Path(__file__).resolve().parent.parent / "src")
    env = {**os.environ, "PYTHONHASHSEED": seed,
           "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])}
    proc = subprocess.run(
        [sys.executable, "-m", "agent_boundary_scan.cli", "scan", str(target), "-f", "json"],
        capture_output=True, text=True, env=env,
    )
    return proc.stdout


@pytest.mark.parametrize("target", [
    _VULN / "langgraph_subgraph.py",
    _VULN / "langgraph_subgraph_invoke.py",
    _VULN / "langgraph_subgraph_imported",
    _SAFE / "langgraph_subgraph_approved.py",
    pytest.param(_VULN / "langgraph_subgraph_ts", marks=needs_ts),
])
def test_output_is_identical_across_hash_seeds(target):
    outputs = {_cli_json(target, seed) for seed in ("0", "12345")}
    assert len(outputs) == 1
    assert '"findings"' in outputs.pop()
