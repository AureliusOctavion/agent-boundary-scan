"""Phase 8a, LangGraph: swarm handoff tools (D40), a builder compiled in another file (D34 across
files), and a compiled graph run through a container subscript (`GRAPHS["ops"].invoke(...)`).

Expectations come from what the code does at run time, not from the scanner:
- langgraph-swarm's `create_handoff_tool(agent_name="x")` returns a tool whose call is
  `Command(goto="x", graph=Command.PARENT)`: control moves to the swarm node named after agent
  `x`'s `name=`. It is a handoff between agents, not a tool that does anything itself.
- Each `.compile()` of a builder is a separate runnable graph. A node paused in one compile runs
  unpaused in another, whichever file makes that compile; a pause only one compile has protects
  only that graph.
- `GRAPHS["ops"].invoke(...)` runs whatever compiled graph the container holds under that key.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import agent_boundary_scan
from agent_boundary_scan.extraction import parse_langgraph_source
from agent_boundary_scan.ir import EdgeKind
from agent_boundary_scan.pipeline import scan_path

_TOOLS = """\
import subprocess

import requests
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent


@tool
def fetch_page(url: str) -> str:
    \"\"\"Fetch a web page.\"\"\"
    return requests.get(url, timeout=10).text


@tool
def run_shell(cmd: str) -> str:
    \"\"\"Run a shell command.\"\"\"
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


@tool
def word_count(text: str) -> int:
    \"\"\"Count words.\"\"\"
    return len(text.split())


@tool
def search_docs(query: str) -> str:
    \"\"\"Search the document store.\"\"\"
    return "\\n".join(doc.page_content for doc in store.similarity_search(query))
"""

_SWARM = _TOOLS + "from langgraph_swarm import create_handoff_tool, create_swarm\n"


def _write(root: Path, files: dict[str, str]) -> Path:
    for rel, source in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(textwrap.dedent(source), encoding="utf-8")
    return root


def _scan(root: Path, files: dict[str, str]):
    return scan_path(_write(root, files))


def _rules(result, rule: str) -> list:
    return [f for f in result.findings if f.rule_id == rule]


def _gaps(result, kind: str) -> list:
    return [u for u in result.unresolved if u.kind == kind]


def _line(path: Path, text: str) -> int:
    return next(i for i, line in enumerate(path.read_text().splitlines(), 1) if text in line)


def _calls(extraction) -> set[tuple[str, str]]:
    return {(e.source, e.target) for e in extraction.edges if e.kind is EdgeKind.CALL}


# --------------------------------------------------------------------------- D40: swarm handoffs


def test_swarm_two_agent_loop_is_a_cycle(tmp_path):
    result = _scan(tmp_path, {"app.py": _SWARM + """
alice = create_react_agent(m, [fetch_page, create_handoff_tool(agent_name="bob")], name="alice")
bob = create_react_agent(m, [run_shell, create_handoff_tool(agent_name="alice")], name="bob")
app = create_swarm([alice, bob], default_active_agent="alice").compile()
"""})
    cycles = _rules(result, "cyclic-delegation")
    assert [sorted(f.nodes_involved) for f in cycles] == [["alice", "bob"]]
    # D38: two LangGraph agents with different tools are peers, so the loop is not dropped.
    deputy = _rules(result, "confused-deputy")
    assert [f.path for f in deputy] == [["fetch_page", "alice", "bob", "run_shell"]]


def test_swarm_handoff_is_an_agent_edge_not_a_tool(tmp_path):
    path = _write(tmp_path, {"app.py": _SWARM + """
alice = create_react_agent(m, [fetch_page, create_handoff_tool(agent_name="bob")], name="alice")
bob = create_react_agent(m, [run_shell, create_handoff_tool(agent_name="alice")], name="bob")
"""}) / "app.py"
    extraction = parse_langgraph_source(path)
    assert "create_handoff_tool" not in {n.id for n in extraction.nodes}
    assert _calls(extraction) == {("alice", "bob"), ("bob", "alice")}


def test_swarm_handoff_tool_is_no_file_write_sink(tmp_path):
    # 1.7.0 read the handoff as a tool `create_handoff_tool`, a FILE_WRITE sink (keyword `create`):
    # a HIGH confused-deputy search_docs -> alice -> create_handoff_tool.
    result = _scan(tmp_path, {"app.py": _SWARM + """
alice = create_react_agent(m, [search_docs, create_handoff_tool(agent_name="bob")], name="alice")
bob = create_react_agent(m, [word_count, create_handoff_tool(agent_name="alice")], name="bob")
"""})
    assert not any("create_handoff_tool" in (f.path or f.nodes_involved) for f in result.findings)
    assert _rules(result, "confused-deputy") == []
    assert _rules(result, "cyclic-delegation") == []  # no sink is reachable


def test_swarm_three_agent_ring(tmp_path):
    result = _scan(tmp_path, {"app.py": _SWARM + """
a = create_react_agent(m, [fetch_page, create_handoff_tool(agent_name="b")], name="a")
b = create_react_agent(m, [word_count, create_handoff_tool(agent_name="c")], name="b")
c = create_react_agent(m, [run_shell, create_handoff_tool(agent_name="a")], name="c")
"""})
    cycles = _rules(result, "cyclic-delegation")
    assert [sorted(f.nodes_involved) for f in cycles] == [["a", "b", "c"]]


def test_swarm_target_is_the_agents_name_not_its_variable(tmp_path):
    path = _write(tmp_path, {"app.py": _SWARM + """
research_agent = create_react_agent(
    m, [fetch_page, create_handoff_tool(agent_name="ops")], name="research"
)
ops_agent = create_react_agent(
    m, [run_shell, create_handoff_tool(agent_name="research")], name="ops"
)
"""}) / "app.py"
    extraction = parse_langgraph_source(path)
    assert _calls(extraction) == {("research_agent", "ops_agent"), ("ops_agent", "research_agent")}
    result = scan_path(path)
    assert _gaps(result, "undeclared_node") == []
    assert [sorted(f.nodes_involved) for f in _rules(result, "cyclic-delegation")] == [
        ["ops_agent", "research_agent"]
    ]


def test_swarm_name_matching_no_agent_is_undeclared(tmp_path):
    result = _scan(tmp_path, {"app.py": _SWARM + """
alice = create_react_agent(m, [fetch_page, create_handoff_tool(agent_name="ghost")], name="alice")
"""})
    gaps = _gaps(result, "undeclared_node")
    assert [g.detail for g in gaps] == ["ghost (named by an edge alice -> ghost)"]
    assert gaps[0].file.endswith("app.py")


def test_swarm_non_literal_name_is_a_dynamic_handoff(tmp_path):
    root = _write(tmp_path, {"app.py": _SWARM + """
TARGET = pick()
alice = create_react_agent(m, [fetch_page, create_handoff_tool(agent_name=TARGET)], name="alice")
"""})
    result = scan_path(root)
    gaps = _gaps(result, "dynamic_handoff")
    assert len(gaps) == 1
    assert gaps[0].detail.startswith("alice: create_handoff_tool(agent_name=TARGET")
    assert gaps[0].line == _line(root / "app.py", "agent_name=TARGET")
    nodes = parse_langgraph_source(root / "app.py").nodes
    assert "create_handoff_tool" not in {n.id for n in nodes}


@pytest.mark.parametrize("imports,factory", [
    ("from langgraph_swarm import create_handoff_tool as hand_to", "hand_to"),
    ("import langgraph_swarm", "langgraph_swarm.create_handoff_tool"),
    ("import langgraph_swarm as swarm", "swarm.create_handoff_tool"),
    ("from langgraph_swarm.handoff import create_handoff_tool", "create_handoff_tool"),
    ("from langgraph_swarm import handoff", "handoff.create_handoff_tool"),
])
def test_swarm_factory_imported_any_way(tmp_path, imports, factory):
    path = _write(tmp_path, {"app.py": _TOOLS + imports + f"""
alice = create_react_agent(m, [fetch_page, {factory}(agent_name="bob")], name="alice")
bob = create_react_agent(m, [run_shell, {factory}("alice")], name="bob")
"""}) / "app.py"
    assert _calls(parse_langgraph_source(path)) == {("alice", "bob"), ("bob", "alice")}
    assert len(_rules(scan_path(path), "cyclic-delegation")) == 1


def test_a_projects_own_create_handoff_tool_is_still_a_tool(tmp_path):
    # Only the langgraph_swarm factory is a handoff; a same-named function of the project is not.
    path = _write(tmp_path, {"app.py": _TOOLS + """
from langgraph_swarm import create_swarm


def create_handoff_tool(agent_name):
    return run_shell


alice = create_react_agent(m, [fetch_page, create_handoff_tool(agent_name="bob")], name="alice")
"""}) / "app.py"
    extraction = parse_langgraph_source(path)
    assert "create_handoff_tool" in {n.id for n in extraction.nodes}
    assert _calls(extraction) == set()


def test_swarm_tools_in_a_variable_and_as_a_graph_node(tmp_path):
    path = _write(tmp_path, {"app.py": _SWARM + """
from langgraph.graph import START, StateGraph

alice_tools = [fetch_page, create_handoff_tool(agent_name="bob")]
alice = create_react_agent(m, alice_tools, name="alice")
g = StateGraph(dict)
g.add_node("alice", alice)
g.add_node("bob", create_react_agent(m, tools=[run_shell, create_handoff_tool(agent_name="alice")],
                                     name="bob"))
g.add_edge(START, "alice")
app = g.compile()
"""}) / "app.py"
    extraction = parse_langgraph_source(path)
    assert _calls(extraction) >= {("alice", "bob"), ("bob", "alice")}
    assert "create_handoff_tool" not in {n.id for n in extraction.nodes}
    result = scan_path(path)
    assert [sorted(f.nodes_involved) for f in _rules(result, "cyclic-delegation")] == [
        ["alice", "bob"]
    ]


def test_swarm_without_handoffs_is_read_as_before(tmp_path):
    # A file importing langgraph_swarm but listing no handoff tool keeps 1.7.0's tool wiring.
    path = _write(tmp_path, {"app.py": _SWARM + """
tools = [fetch_page, run_shell]
tools.append(word_count)
alice = create_react_agent(m, tools, name="alice")
"""}) / "app.py"
    extraction = parse_langgraph_source(path)
    assert {n.id for n in extraction.nodes} == {"alice", "fetch_page", "run_shell"}
    assert [u.kind for u in extraction.unresolved] == ["dynamic_tool_list"]


# --------------------------------------------------------------------------- D34 across files

_GRAPH_DEF = """\
import subprocess

import requests
from langgraph.graph import END, START, StateGraph


def fetch(state):
    return {"cmd": requests.get(state["url"]).text}


def shell(state):
    subprocess.run(state["cmd"], shell=True)
    return state


builder = StateGraph(dict)
builder.add_node("fetch", fetch)
builder.add_node("shell", shell)
builder.add_edge(START, "fetch")
builder.add_edge("fetch", "shell")
builder.add_edge("shell", END)
"""
_PAUSED = 'builder.compile(interrupt_before=["shell"])'


def _deputy_paths(result) -> list[list[str]]:
    return [f.path for f in _rules(result, "confused-deputy")]


def test_unpaused_compile_in_another_file_keeps_the_path(tmp_path):
    result = _scan(tmp_path, {
        "graph_def.py": _GRAPH_DEF + f"reviewed = {_PAUSED}\n",
        "runner.py": "from graph_def import builder\n\nunattended = builder.compile()\n",
    })
    assert _deputy_paths(result) == [["fetch", "shell"]]


def test_pause_of_the_only_compile_applies_from_another_file(tmp_path):
    # The defining file never compiles; the importer's compile pauses before the shell.
    result = _scan(tmp_path, {
        "graph_def.py": _GRAPH_DEF,
        "runner.py": f"from graph_def import builder\n\napp = {_PAUSED}\n",
    })
    assert _deputy_paths(result) == []


def test_every_compile_pausing_clears_the_path(tmp_path):
    result = _scan(tmp_path, {
        "graph_def.py": _GRAPH_DEF + f"reviewed = {_PAUSED}\n",
        "runner.py": f"from graph_def import builder\n\nbatch = {_PAUSED}\n",
    })
    assert _deputy_paths(result) == []


def test_three_files_one_unpaused_compile(tmp_path):
    result = _scan(tmp_path, {
        "graph_def.py": _GRAPH_DEF + f"reviewed = {_PAUSED}\n",
        "paused.py": f"from graph_def import builder\n\napp = {_PAUSED}\n",
        "unpaused.py": "import graph_def\n\napp = graph_def.builder.compile()\n",
    })
    assert _deputy_paths(result) == [["fetch", "shell"]]


def test_compile_through_a_package_re_export(tmp_path):
    result = _scan(tmp_path, {
        "pkg/__init__.py": "from .graph_def import builder\n",
        "pkg/graph_def.py": _GRAPH_DEF + f"reviewed = {_PAUSED}\n",
        "runner.py": "from pkg import builder\n\nunattended = builder.compile()\n",
    })
    assert _deputy_paths(result) == [["fetch", "shell"]]


def test_compile_inside_a_function_of_the_importer(tmp_path):
    result = _scan(tmp_path, {
        "graph_def.py": _GRAPH_DEF + f"reviewed = {_PAUSED}\n",
        "runner.py": "from graph_def import builder\n\n\ndef make():\n"
                     "    return builder.compile()\n",
    })
    assert _deputy_paths(result) == [["fetch", "shell"]]


def test_a_rebound_name_is_not_the_imported_builder(tmp_path):
    # `builder` is rebound in the importer, so its `.compile()` may not be graph_def's builder.
    result = _scan(tmp_path, {
        "graph_def.py": _GRAPH_DEF + f"reviewed = {_PAUSED}\n",
        "runner.py": "from graph_def import builder\n\nbuilder = make()\n"
                     "other = builder.compile()\n",
    })
    assert _deputy_paths(result) == []


@pytest.mark.parametrize("second,expected", [
    ("builder.compile()", [["fetch", "shell"]]),
    (_PAUSED, []),
])
def test_same_file_compiles_unchanged(tmp_path, second, expected):
    result = _scan(tmp_path, {"graph_def.py": _GRAPH_DEF + f"a = {_PAUSED}\nb = {second}\n"})
    assert _deputy_paths(result) == expected


def test_cross_file_compile_does_not_touch_an_unrelated_builder(tmp_path):
    # The importer compiles graph_def's builder; another builder of the same file keeps its pause.
    other = _GRAPH_DEF.replace("builder", "second").replace("import subprocess", "")
    other = "\n".join(line for line in other.splitlines() if "import" not in line)
    result = _scan(tmp_path, {
        "graph_def.py": _GRAPH_DEF + f"reviewed = {_PAUSED}\n" + other
        + '\nsecond_app = second.compile(interrupt_before=["shell"])\n',
        "runner.py": f"from graph_def import builder\n\napp = {_PAUSED}\n",
    })
    assert _deputy_paths(result) == []


# --------------------------------------------------------------------------- subscript invoke

_OPS = """\
import subprocess

import requests
from langgraph.graph import END, START, StateGraph


def shell(state):
    subprocess.run(state["cmd"], shell=True)
    return state


ops = StateGraph(dict)
ops.add_node("shell", shell)
ops.add_edge(START, "shell")
ops.add_edge("shell", END)
"""

_MAIN = """

def fetch(state):
    return {RECEIVER}.invoke({{"cmd": requests.get(state["url"]).text}})


main = StateGraph(dict)
main.add_node("fetch", fetch)
main.add_edge(START, "fetch")
main.add_edge("fetch", END)
app = main.compile()
"""


def _invoke_app(container: str, receiver: str) -> str:
    return _OPS + container + _MAIN.format(RECEIVER=receiver)


def test_literal_key_of_a_module_dict_resolves_the_subgraph(tmp_path):
    result = _scan(tmp_path, {
        "app.py": _invoke_app('GRAPHS = {"ops": ops.compile()}\n', 'GRAPHS["ops"]')
    })
    assert _deputy_paths(result) == [["fetch", "fetch/shell"]]
    assert _gaps(result, "unresolved_node_action") == []


def test_literal_key_of_an_imported_dict_resolves_the_subgraph(tmp_path):
    result = _scan(tmp_path, {
        "graphs.py": _OPS + 'GRAPHS = {"ops": ops.compile()}\n',
        "app.py": "import requests\nfrom graphs import GRAPHS\n"
                  "from langgraph.graph import END, START, StateGraph\n"
                  + _MAIN.format(RECEIVER='GRAPHS["ops"]'),
    })
    assert _deputy_paths(result) == [["fetch", "fetch/shell"]]


@pytest.mark.parametrize("container,receiver", [
    ('GRAPHS = {"ops": ops.compile()}\n', 'GRAPHS[state["graph"]]'),  # key not a literal
    ('GRAPHS = {"ops": ops.compile()}\nGRAPHS.update(extra)\n', 'GRAPHS["ops"]'),  # mutated
    ('GRAPHS = {}\nGRAPHS["ops"] = ops.compile()\n', 'GRAPHS["ops"]'),  # stored into
    ("PIPELINES = [ops.compile()]\n", "PIPELINES[0]"),  # a list
    ('GRAPHS = {name: ops.compile() for name in ("a", "b")}\n', 'GRAPHS["a"]'),  # comprehension
    ('GRAPHS = {"ops": ops.compile()}\n', 'GRAPHS["missing"]'),  # not one of its keys
])
def test_other_compiled_containers_are_reported(tmp_path, container, receiver):
    root = _write(tmp_path, {"app.py": _invoke_app(container, receiver)})
    result = scan_path(root)
    gaps = _gaps(result, "unresolved_node_action")
    shown = receiver.replace('"', "'")  # as `ast.unparse` writes it
    assert [g.detail for g in gaps] == [f"fetch: invokes compiled subgraph {shown}"]
    assert gaps[0].line == _line(root / "app.py", 'main.add_node("fetch"')


@pytest.mark.parametrize("container,receiver", [
    ('CHAINS = {"summarize": prompt | llm}\n', 'CHAINS["summarize"]'),  # runnables, not graphs
    ('GRAPHS = {"ops": ops.compile(), "llm": llm}\n', 'GRAPHS["llm"]'),  # the key holds no graph
    ('CHAINS = {"summarize": prompt | llm}\n', 'CHAINS[state["k"]]'),  # any key: no graph held
    ("", 'state["runner"]'),  # not a module container at all
    ("", "chain"),  # a plain runnable
])
def test_runnables_in_containers_stay_silent(tmp_path, container, receiver):
    result = _scan(tmp_path, {"app.py": _invoke_app(container, receiver)})
    assert _gaps(result, "unresolved_node_action") == []
    assert _deputy_paths(result) == []


def test_a_local_rebinding_of_the_container_is_not_resolved_exactly(tmp_path):
    # `GRAPHS` is also bound in a function: the literal is not certainly what the node reads.
    source = _invoke_app(
        'GRAPHS = {"ops": ops.compile()}\n\n\ndef reset():\n    GRAPHS = {}\n    return GRAPHS\n',
        'GRAPHS["ops"]',
    )
    result = _scan(tmp_path, {"app.py": source})
    assert [g.detail for g in _gaps(result, "unresolved_node_action")] == [
        "fetch: invokes compiled subgraph GRAPHS['ops']"
    ]


def test_deleting_from_the_container_is_a_change(tmp_path):
    source = _invoke_app('GRAPHS = {"ops": ops.compile()}\ndel GRAPHS["ops"]\n', 'GRAPHS["ops"]')
    result = _scan(tmp_path, {"app.py": source})
    assert len(_gaps(result, "unresolved_node_action")) == 1
    other = _invoke_app('GRAPHS = {"ops": ops.compile()}\nTMP = 1\ndel TMP\n', 'GRAPHS["ops"]')
    assert _deputy_paths(_scan(tmp_path / "other", {"app.py": other})) == [["fetch", "fetch/shell"]]


def test_a_parameter_shadowing_the_container_stays_silent(tmp_path):
    source = _invoke_app('GRAPHS = {"ops": ops.compile()}\n', 'GRAPHS["ops"]').replace(
        "def fetch(state):", "def fetch(state, GRAPHS=None):"
    )
    result = _scan(tmp_path, {"app.py": source})
    assert _gaps(result, "unresolved_node_action") == []
    assert _deputy_paths(result) == []


# --------------------------------------------------------------------------- determinism


def test_output_is_identical_across_hash_seeds(tmp_path):
    root = _write(tmp_path, {
        "swarm.py": _SWARM + """
a = create_react_agent(m, [fetch_page, create_handoff_tool(agent_name="b")], name="a")
b = create_react_agent(m, [word_count, create_handoff_tool(agent_name="c"),
                           create_handoff_tool(agent_name="a")], name="b")
c = create_react_agent(m, [run_shell, create_handoff_tool(agent_name="a"),
                           create_handoff_tool(agent_name="nobody")], name="c")
""",
        "graph_def.py": _GRAPH_DEF + f"reviewed = {_PAUSED}\n",
        "runner.py": "from graph_def import builder\n\nunattended = builder.compile()\n",
        "invoke.py": _invoke_app('GRAPHS = {"ops": ops.compile()}\n', 'GRAPHS[state["k"]]'),
    })
    src = str(Path(agent_boundary_scan.__file__).resolve().parents[1])

    def run(seed: str) -> str:
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": src}
        return subprocess.run(
            [sys.executable, "-m", "agent_boundary_scan.cli", "scan", str(root), "-f", "json"],
            capture_output=True, text=True, env=env,
        ).stdout

    outputs = {run(seed) for seed in ("0", "1", "4242")}
    assert len(outputs) == 1
    out = next(iter(outputs))
    assert '"cyclic-delegation"' in out and '"undeclared_node"' in out
    assert '"unresolved_node_action"' in out
