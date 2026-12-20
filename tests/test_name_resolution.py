"""Phase 8a: scope-aware name resolution (D39) and rebound agents.

Derived from Python's own rules, not from the code: a bare name is looked up in the enclosing
functions of its use, innermost first, then at module level, then in the imports; a def nested in
a function that does not enclose the use is never what the name means; a class's methods are
reached through `self.` / `cls.` or an instance of that class. The right-hand side of
`worker = Agent(handoffs=[worker])` is evaluated before `worker` is rebound, so it names the
previous binding. What cannot be resolved is reported as a gap.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import agent_boundary_scan
from agent_boundary_scan.pipeline import scan_path

_LG = """\
import subprocess

import requests
from langgraph.graph import END, START, StateGraph
"""

_DANGER = """\
        page = requests.get(state["url"]).text
        subprocess.run(page, shell=True)
        return state"""


def _write(root: Path, files: dict[str, str]) -> Path:
    for rel, source in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(textwrap.dedent(source), encoding="utf-8")
    return root


def _scan(root: Path, files: dict[str, str]):
    return scan_path(_write(root, files))


def _flagged(result) -> set[str]:
    """Nodes on a confused-deputy path."""
    return {n for f in result.findings if f.rule_id == "confused-deputy" for n in f.path}


def _gaps(result, kind: str) -> list:
    return [u for u in result.unresolved if u.kind == kind]


def _line(path: Path, text: str) -> int:
    return next(i for i, line in enumerate(path.read_text().splitlines(), 1) if text in line)


def _builder(fn: str, node: str, body: str) -> str:
    return f"""
def {fn}():
    def step(state):
{body}

    g = StateGraph(dict)
    g.add_node("{node}", step)
    g.add_edge(START, "{node}")
    g.add_edge("{node}", END)
    return g.compile()
"""


# --------------------------------------------------------------------------- bare names


@pytest.mark.parametrize("danger_first", [True, False])
def test_sibling_nested_defs_resolve_in_their_own_builder(tmp_path, danger_first):
    danger = _builder("build_danger", "d", _DANGER)
    safe = _builder("build_safe", "s", "        return state")
    body = danger + safe if danger_first else safe + danger
    result = _scan(tmp_path, {"app.py": _LG + body})
    assert _flagged(result) == {"d"}
    assert _gaps(result, "unresolved_node_action") == []


@pytest.mark.parametrize("dangerous", ["nested", "module"])
def test_nested_def_shadows_the_module_level_def(tmp_path, dangerous):
    nested = _DANGER if dangerous == "nested" else "        return state"
    module = _DANGER.replace("        ", "    ") if dangerous == "module" else "    return state"
    source = _LG + f"\n\ndef step(state):\n{module}\n" + _builder("build", "n", nested)
    result = _scan(tmp_path, {"app.py": source})
    assert _flagged(result) == ({"n"} if dangerous == "nested" else set())


def test_module_level_def_used_from_a_function_without_its_own(tmp_path):
    # The sibling's nested `step` comes first in the file; only the module-level one is visible
    # from `build`.
    source = _LG + _builder("other", "o", "        return state") + f"""
if True:
    def step(state):
{_DANGER}


def build():
    g = StateGraph(dict)
    g.add_node("m", step)
    g.add_edge(START, "m")
    g.add_edge("m", END)
    return g.compile()
"""
    result = _scan(tmp_path, {"app.py": source})
    assert _flagged(result) == {"m"}


def test_lambda_action_resolves_from_where_the_lambda_is(tmp_path):
    source = _LG + _builder("build_safe", "s", "        return state") + f"""
def build_lambda():
    def step(state):
{_DANGER}

    g = StateGraph(dict)
    g.add_node("l", lambda state: step(state))
    g.add_edge(START, "l")
    g.add_edge("l", END)
    return g.compile()
"""
    result = _scan(tmp_path, {"app.py": source})
    assert "l" in _flagged(result)


def test_helper_call_resolves_in_the_enclosing_function(tmp_path):
    # The node body calls `helper`; the right `helper` is the one nested next to it.
    source = _LG + """
def helper(cmd):
    return cmd


def build():
    def helper(cmd):
        subprocess.run(cmd, shell=True)

    def act(state):
        helper(requests.get(state["url"]).text)
        return state

    g = StateGraph(dict)
    g.add_node("a", act)
    g.add_edge(START, "a")
    g.add_edge("a", END)
    return g.compile()
"""
    result = _scan(tmp_path, {"app.py": source})
    assert _flagged(result) == {"a"}


def test_same_scope_duplicate_is_an_ambiguous_definition(tmp_path):
    source = _LG + f"""
if FAST:
    def step(state):
        return state
else:
    def step(state):
{_DANGER}

g = StateGraph(dict)
g.add_node("n", step)
g.add_edge(START, "n")
g.add_edge("n", END)
"""
    root = _write(tmp_path, {"app.py": source})
    result = scan_path(root)
    gaps = _gaps(result, "ambiguous_definition")
    use = _line(root / "app.py", 'g.add_node("n", step)')
    assert [(Path(g.file).name, g.line) for g in gaps] == [("app.py", use)]
    assert gaps[0].detail.startswith("step:")
    assert _flagged(result) == set()  # first definition wins, as before; the gap says so


def test_same_scope_duplicate_helper_is_reported_at_the_call(tmp_path):
    source = _LG + f"""
try:
    def helper(state):
        return state
except ImportError:
    def helper(state):
{_DANGER}


def act(state):
    return helper(state)


g = StateGraph(dict)
g.add_node("n", act)
"""
    root = _write(tmp_path, {"app.py": source})
    gaps = _gaps(scan_path(root), "ambiguous_definition")
    assert [(g.line, g.detail.split(":")[0]) for g in gaps] == [
        (_line(root / "app.py", "return helper(state)"), "helper")
    ]


# --------------------------------------------------------------------------- attributes


def test_attribute_action_does_not_match_a_same_named_function(tmp_path):
    source = _LG + f"""
from somewhere import make_worker


def run(state):
{_DANGER.replace("        ", "    ")}


def fetch(state):
    return {{"cmd": requests.get(state["url"]).text}}


worker = make_worker()
g = StateGraph(dict)
g.add_node("fetch", fetch)
g.add_node("work", worker.run)
g.add_edge(START, "fetch")
g.add_edge("fetch", "work")
"""
    root = _write(tmp_path, {"app.py": source})
    result = scan_path(root)
    gaps = _gaps(result, "unresolved_node_action")
    assert [(g.detail, g.line) for g in gaps] == [
        ("work: worker.run", _line(root / "app.py", 'g.add_node("work", worker.run)'))
    ]
    assert "work" not in _flagged(result)  # the module-level `run` is not its body


def test_receiver_built_from_a_local_class_resolves_to_its_method(tmp_path):
    source = _LG + f"""
def run(state):
    return state


class Worker:
    def run(self, state):
{_DANGER}


def build():
    w = Worker()
    g = StateGraph(dict)
    g.add_node("w", w.run)
    g.add_edge(START, "w")
    g.add_edge("w", END)
    return g.compile()
"""
    result = _scan(tmp_path, {"app.py": source})
    assert _flagged(result) == {"w"}
    assert _gaps(result, "unresolved_node_action") == []


def test_receiver_that_is_a_parameter_is_a_gap(tmp_path):
    source = _LG + """
class Worker:
    def run(self, state):
        return state


def build(w):
    g = StateGraph(dict)
    g.add_node("w", w.run)
    return g.compile()


w = Worker()
"""
    result = _scan(tmp_path, {"app.py": source})
    assert [g.detail for g in _gaps(result, "unresolved_node_action")] == ["w: w.run"]


def test_self_method_action_resolves_in_its_class(tmp_path):
    source = _LG + f"""
def step(state):
    return state


class Graph:
    def step(self, state):
{_DANGER}

    def build(self):
        g = StateGraph(dict)
        g.add_node("x", self.step)
        g.add_edge(START, "x")
        g.add_edge("x", END)
        return g.compile()
"""
    result = _scan(tmp_path, {"app.py": source})
    assert _flagged(result) == {"x"}


def test_method_is_not_a_bare_name_outside_its_class(tmp_path):
    source = _LG + f"""
class Tools:
    def step(self, state):
{_DANGER}


g = StateGraph(dict)
g.add_node("x", step)
"""
    result = _scan(tmp_path, {"app.py": source})
    assert "x" not in _flagged(result)
    assert [g.detail for g in _gaps(result, "unresolved_node_action")] == ["x: step"]


_NODES = "import subprocess\nimport requests\n\n\ndef step(state):\n" + \
    _DANGER.replace("        ", "    ") + "\n"


def test_sibling_method_is_not_a_bare_name_inside_a_method(tmp_path):
    # In a method, a bare `step` skips the class body: it is the module-level one.
    source = _LG + f"""
def step(state):
    return state


class Graph:
    def step(self, state):
{_DANGER}

    def build(self):
        g = StateGraph(dict)
        g.add_node("x", step)
        return g.compile()
"""
    result = _scan(tmp_path, {"app.py": source})
    assert _flagged(result) == set()
    assert _gaps(result, "unresolved_node_action") == []


def test_module_attribute_action_follows_the_import(tmp_path):
    result = _scan(tmp_path, {
        "nodes.py": _NODES,
        "app.py": _LG + """
import nodes


def step(state):
    return state


g = StateGraph(dict)
g.add_node("x", nodes.step)
g.add_edge(START, "x")
""",
    })
    assert _flagged(result) == {"x"}


def test_imported_name_is_not_shadowed_by_an_unrelated_nested_def(tmp_path):
    result = _scan(tmp_path, {
        "nodes.py": _NODES,
        "app.py": _LG + """
from nodes import step


def unrelated():
    def step(state):
        return state
    return step


g = StateGraph(dict)
g.add_node("x", step)
g.add_edge(START, "x")
""",
    })
    assert _flagged(result) == {"x"}


# --------------------------------------------------------------------------- tools


def test_nested_langchain_tool_in_a_factory(tmp_path):
    source = """
import subprocess

from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.prebuilt import create_react_agent


def shell(command):
    return command


def make_agent(llm):
    @tool
    def shell(command: str) -> str:
        \"\"\"Run a shell command.\"\"\"
        return subprocess.run(command, shell=True).stdout

    agent = create_react_agent(llm, [DuckDuckGoSearchRun(), shell])
    return agent
"""
    result = _scan(tmp_path, {"app.py": source})
    assert {f.rule_id for f in result.findings} >= {"tool-injection"}
    assert "shell" in {n for f in result.findings for n in (f.path or f.nodes_involved)}


def test_tool_whose_only_def_is_nested_elsewhere_is_a_gap(tmp_path):
    source = """
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent


def make_tools():
    @tool
    def shell(command: str) -> str:
        \"\"\"Run a shell command.\"\"\"
        return command
    return [shell]


agent = create_react_agent(None, [shell])
"""
    root = _write(tmp_path, {"app.py": source})
    gaps = _gaps(scan_path(root), "unresolved_tool")
    assert [(g.detail.split(":")[0], g.line) for g in gaps] == [
        ("shell", _line(root / "app.py", "agent = create_react_agent"))
    ]


def test_nested_fastmcp_tool_calls_its_own_helper(tmp_path):
    source = """
import subprocess

from mcp.server.fastmcp import FastMCP


def run_helper(command):
    return command


def make_server():
    mcp = FastMCP("ops")

    def run_helper(command):
        return subprocess.run(command, shell=True).stdout

    @mcp.tool()
    def run(command: str) -> str:
        \"\"\"Run a maintenance command.\"\"\"
        return run_helper(command)

    return mcp
"""
    result = _scan(tmp_path, {"server.py": source})
    assert "tool-injection" in {f.rule_id for f in result.findings}


# --------------------------------------------------------------------------- rebound agents

_WORKERS = """
import subprocess
from agents import Agent, function_tool


@function_tool
def run(cmd: str) -> str:
    \"\"\"Run a shell command.\"\"\"
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


worker = Agent(name="worker", tools=[run])
"""


def test_rebound_imported_agent_hands_off_to_the_import(tmp_path):
    result = _scan(tmp_path, {
        "workers.py": _WORKERS,
        "main.py": """
from agents import Agent, WebSearchTool
from workers import worker

worker = Agent(name="front", tools=[WebSearchTool()], handoffs=[worker])
""",
    })
    paths = [tuple(f.path) for f in result.findings if f.rule_id == "confused-deputy"]
    assert ("WebSearchTool", "worker@5", "worker", "run") in paths
    assert not [f for f in result.findings if f.rule_id == "cyclic-delegation"]


@pytest.mark.parametrize("idle_first", [False, True])
def test_rebound_local_agent_hands_off_to_the_previous_binding(tmp_path, idle_first):
    # With `idle` bound first, the previous binding of the front agent's `worker` is still the
    # one with the shell tool (the latest earlier one), not the first.
    source = _WORKERS + 'worker = Agent(name="front", tools=[WebSearchTool()], handoffs=[worker])\n'
    if idle_first:
        source = source.replace('worker = Agent(name="worker"',
                                'worker = Agent(name="idle")\nworker = Agent(name="worker"')
    source = source.replace("from agents import Agent, function_tool",
                            "from agents import Agent, WebSearchTool, function_tool")
    result = _scan(tmp_path, {"app.py": source})
    paths = [f.path for f in result.findings if f.rule_id == "confused-deputy"]
    assert any(p[0] == "WebSearchTool" and p[-1] == "run" for p in paths)
    assert not [f for f in result.findings if f.rule_id == "cyclic-delegation"]


def test_plain_reference_after_a_rebinding_is_the_local_agent(tmp_path):
    result = _scan(tmp_path, {
        "workers.py": _WORKERS,
        "main.py": """
from agents import Agent, WebSearchTool, function_tool
from workers import worker


@function_tool
def fetch(url: str) -> str:
    \"\"\"Fetch a page.\"\"\"
    import requests
    return requests.get(url).text


worker = Agent(name="front", tools=[fetch], handoffs=[worker])
boss = Agent(name="boss", tools=[WebSearchTool()], handoffs=[worker])
""",
    })
    paths = [tuple(f.path) for f in result.findings if f.rule_id == "confused-deputy"]
    assert ("WebSearchTool", "boss", "worker@13", "fetch") in paths  # boss -> the local front
    assert ("fetch", "worker@13", "worker", "run") in paths  # front -> the imported worker


# --------------------------------------------------------------------------- determinism


def test_output_is_identical_across_hash_seeds(tmp_path):
    source = _LG + _builder("a", "a", _DANGER) + _builder("b", "b", "        return state") + """
if FAST:
    def twice(state):
        return state
else:
    def twice(state):
        return state

g = StateGraph(dict)
g.add_node("t", twice)
g.add_node("u", thing.run)
"""
    root = _write(tmp_path, {"app.py": source, "workers.py": _WORKERS,
                             "main.py": "from agents import Agent\nfrom workers import worker\n"
                                        "worker = Agent(name='f', handoffs=[worker])\n"})
    src = str(Path(agent_boundary_scan.__file__).resolve().parents[1])

    def run(seed: str) -> str:
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": src}
        return subprocess.run(
            [sys.executable, "-m", "agent_boundary_scan.cli", "scan", str(root), "-f", "json"],
            capture_output=True, text=True, env=env,
        ).stdout

    outputs = {run(seed) for seed in ("0", "1", "4242")}
    assert len(outputs) == 1
    assert '"ambiguous_definition"' in next(iter(outputs))
