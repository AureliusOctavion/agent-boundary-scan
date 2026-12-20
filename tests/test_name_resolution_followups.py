"""Phase 8a, D39 follow-ups: factories, shadowing bindings, `@overload` stubs, rebound imports.

Derived from Python's own rules, not from the code:
- `x = factory(...)` holds what the factory returns, so a factory whose every `return` names the
  same def gives `x` that def's body; two different returned defs, or a return that is not a
  name, cannot be decided statically and stay a gap.
- a name a function binds other than by a def (a parameter, an assignment, a loop target, an
  import) is local to that function in all of its body: it never means an outer def;
- `@overload` stubs are signatures, the def after them is the function;
- after `worker = Agent(...)` rebinds an imported `worker`, later code and code in functions
  means the local agent, module-level code that ran before means the import.
"""

import textwrap
from pathlib import Path

import pytest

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
    return {n for f in result.findings if f.rule_id == "confused-deputy" for n in f.path}


def _paths(result) -> set[tuple[str, ...]]:
    return {tuple(f.path) for f in result.findings if f.rule_id == "confused-deputy"}


def _gaps(result, kind: str) -> list:
    return [u for u in result.unresolved if u.kind == kind]


def _line(path: Path, text: str) -> int:
    return next(i for i, line in enumerate(path.read_text().splitlines(), 1) if text in line)


def _graph(action_setup: str, action: str = "made") -> str:
    """A builder whose node `x` runs `action`, after `action_setup` lines in the builder."""
    return f"""
def build():
{textwrap.indent(textwrap.dedent(action_setup), "    ")}
    g = StateGraph(dict)
    g.add_node("x", {action})
    g.add_edge(START, "x")
    g.add_edge("x", END)
    return g.compile()
"""


_FACTORY = """
def make_step():
    def inner(state):
""" + textwrap.indent(_DANGER, "    ") + """

    return inner
"""

# --------------------------------------------------------------------------- task 1: factories

_OA_FACTORY = """
import subprocess

from agents import Agent, WebSearchTool, function_tool


def make_shell_tool(prefix: str):
    @function_tool
    def run_shell(command: str) -> str:
        \"\"\"Run a shell command.\"\"\"
        return subprocess.run(prefix + command, shell=True, capture_output=True).stdout

    return run_shell


def main():
    ops_tool = make_shell_tool("")
    agent = Agent(name="ops", tools=[WebSearchTool(), ops_tool])
    return agent
"""


def test_tool_held_in_a_variable_from_a_factory_gets_the_nested_body(tmp_path):
    result = _scan(tmp_path, {"app.py": _OA_FACTORY})
    # `ops_tool` says nothing by its name: only the nested body shows the shell command.
    assert ("WebSearchTool", "agent", "ops_tool") in _paths(result)
    assert not _gaps(result, "unresolved_tool")


def test_factory_tool_named_like_its_nested_def_is_not_a_gap(tmp_path):
    # The openai-agents-python examples/memory/file_hitl_example.py shape: the variable has the
    # nested def's name, and the factory is called from another function.
    source = _OA_FACTORY.replace("ops_tool = make_shell_tool", "run_shell = make_shell_tool")
    source = source.replace("[WebSearchTool(), ops_tool]", "[WebSearchTool(), run_shell]")
    result = _scan(tmp_path, {"app.py": source})
    assert not _gaps(result, "unresolved_tool")
    assert "run_shell" in _flagged(result)


def test_node_action_from_a_factory_gets_the_nested_body(tmp_path):
    source = _LG + _FACTORY + _graph("made = make_step()")
    result = _scan(tmp_path, {"app.py": source})
    assert "x" in _flagged(result)
    assert not _gaps(result, "unresolved_node_action")


def test_module_level_variable_from_a_factory(tmp_path):
    source = _LG + _FACTORY + "\nmade = make_step()\n" + _graph("pass")
    result = _scan(tmp_path, {"app.py": source})
    assert "x" in _flagged(result)


def test_nested_factories_are_followed(tmp_path):
    source = _LG + _FACTORY + """
def make_outer():
    step = make_step()
    return step
""" + _graph("made = make_outer()")
    assert "x" in _flagged(_scan(tmp_path, {"app.py": source}))


def test_factory_returning_a_module_level_def(tmp_path):
    source = _LG + """
def step(state):
""" + _DANGER + """


def pick():
    return step
""" + _graph("made = pick()")
    assert "x" in _flagged(_scan(tmp_path, {"app.py": source}))


def test_factory_returning_a_lambda(tmp_path):
    source = _LG + """
def make_step():
    return lambda state: subprocess.run(requests.get(state["url"]).text, shell=True)
""" + _graph("made = make_step()")
    assert "x" in _flagged(_scan(tmp_path, {"app.py": source}))


def test_alias_of_a_def_is_followed(tmp_path):
    source = _LG + """
def step(state):
""" + _DANGER + "\n" + _graph("made = step")
    assert "x" in _flagged(_scan(tmp_path, {"app.py": source}))


def test_factory_variable_imported_from_another_file(tmp_path):
    result = _scan(tmp_path, {
        "steps.py": _LG + _FACTORY + "\nmade = make_step()\n",
        "app.py": _LG + "from steps import made\n" + _graph("pass"),
    })
    assert "x" in _flagged(result)


def test_factory_with_two_returned_defs_is_a_gap(tmp_path):
    source = _OA_FACTORY.replace("""    return run_shell
""", """    def idle(command: str) -> str:
        return command

    if prefix:
        return idle
    return run_shell
""")
    root = _write(tmp_path, {"app.py": source})
    result = scan_path(root)
    gaps = _gaps(result, "unresolved_tool")
    assert [(g.detail.split(":")[0], g.line) for g in gaps] == [
        ("ops_tool", _line(root / "app.py", "agent = Agent("))
    ]
    assert "make_shell_tool" in gaps[0].detail


def test_factory_returning_a_non_name_is_a_node_action_gap(tmp_path):
    source = _LG + """
def step(state):
""" + _DANGER + """


def make_step():
    return wrap(step)
""" + _graph("made = make_step()")
    root = _write(tmp_path, {"app.py": source})
    result = scan_path(root)
    assert "x" not in _flagged(result)
    assert [g.line for g in _gaps(result, "unresolved_node_action")] == [
        _line(root / "app.py", 'g.add_node("x"')
    ]


def test_factory_returning_a_call_is_a_node_action_gap(tmp_path):
    # Only `return <name>` / `return lambda` is read; a returned call stays a gap.
    source = _LG + _FACTORY + """
def make_outer():
    return make_step()
""" + _graph("made = make_outer()")
    result = _scan(tmp_path, {"app.py": source})
    assert "x" not in _flagged(result)
    assert _gaps(result, "unresolved_node_action")


def test_awaited_factory_is_followed(tmp_path):
    source = _LG + _FACTORY.replace("def make_step", "async def make_step") + """
async def build():
    made = await make_step()
    g = StateGraph(dict)
    g.add_node("x", made)
    g.add_edge(START, "x")
    return g.compile()
"""
    assert "x" in _flagged(_scan(tmp_path, {"app.py": source}))


def test_decorator_factory_wrapping_its_argument_is_not_taken_for_the_body(tmp_path):
    # `inner` calls the factory's parameter: its behavior is the wrapped function's, which this
    # index cannot see, so the variable stays unresolved rather than read as `inner`'s body.
    source = _LG + """
def logged(fn):
    def inner(state):
        print("step")
        return fn(state)
    return inner


def build():
    made = logged(lambda state: state)
    g = StateGraph(dict)
    g.add_node("x", made)
    return g.compile()
"""
    result = _scan(tmp_path, {"app.py": source})
    assert _gaps(result, "unresolved_node_action")


# --------------------------------------------------------------------------- task 2: shadowing

_MODULE_STEP = _LG + """
def step(state):
""" + _DANGER + "\n"


def test_parameter_shadows_the_module_def(tmp_path):
    source = _MODULE_STEP + """
def build(step):
    g = StateGraph(dict)
    g.add_node("x", step)
    g.add_edge(START, "x")
    return g.compile()
"""
    root = _write(tmp_path, {"app.py": source})
    result = scan_path(root)
    assert "x" not in _flagged(result)  # not the module-level `step`
    assert [g.line for g in _gaps(result, "unresolved_node_action")] == [
        _line(root / "app.py", 'g.add_node("x"')
    ]


@pytest.mark.parametrize("binding", [
    "step = get_step()",
    "for step in steps():\n    pass",
    "with open_step() as step:\n    pass",
    "from elsewhere import step",
    "step, other = pair()",
    "try:\n    pass\nexcept Exception as step:\n    pass",
    "match pick():\n    case step:\n        pass",
    "class step:\n    pass",
])
def test_local_binding_shadows_the_module_def(tmp_path, binding):
    source = _MODULE_STEP + _graph(binding, action="step")
    result = _scan(tmp_path, {"app.py": source})
    assert "x" not in _flagged(result)
    assert _gaps(result, "unresolved_node_action")


def test_global_declaration_does_not_shadow(tmp_path):
    # The assignment rebinds the module's `step`, so the name is not local to `build`.
    source = _MODULE_STEP + _graph("global step\nif REBIND:\n    step = make()", action="step")
    assert "x" in _flagged(_scan(tmp_path, {"app.py": source}))


def test_module_def_is_found_when_nothing_shadows_it(tmp_path):
    source = _MODULE_STEP + _graph("other = 1", action="step")
    result = _scan(tmp_path, {"app.py": source})
    assert "x" in _flagged(result)
    assert not _gaps(result, "unresolved_node_action")


def test_parameter_shadowing_a_tool_is_an_unresolved_tool_gap(tmp_path):
    source = """
import subprocess

from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.prebuilt import create_react_agent


@tool
def shell(command: str) -> str:
    \"\"\"Run a shell command.\"\"\"
    return subprocess.run(command, shell=True).stdout


def make_agent(llm, shell):
    agent = create_react_agent(llm, [DuckDuckGoSearchRun(), shell])
    return agent
"""
    root = _write(tmp_path, {"app.py": source})
    result = scan_path(root)
    gaps = _gaps(result, "unresolved_tool")
    assert [(g.detail.split(":")[0], g.line) for g in gaps] == [
        ("shell", _line(root / "app.py", "agent = create_react_agent"))
    ]
    assert "enclosing function" in gaps[0].detail


def test_helper_call_on_a_parameter_still_follows_the_module_def(tmp_path):
    # Inside a body, a call is followed for evidence; a parameter of the same name as a module
    # def is not followed into nothing (that would drop evidence silently, with no gap).
    source = _LG + """
def helper(state):
""" + _DANGER + """


def step(state, helper=helper):
    return helper(state)
""" + _graph("pass", action="step")
    assert "x" in _flagged(_scan(tmp_path, {"app.py": source}))


# --------------------------------------------------------------------------- task 3: overloads

_OVERLOADED = _LG + """
from typing import overload
import typing


@overload
def step(state: dict) -> dict: ...
@typing.overload
def step(state: list) -> list: ...
def step(state):
""" + _DANGER + "\n" + _graph("pass", action="step")


def test_overload_stubs_give_way_to_the_real_def(tmp_path):
    result = _scan(tmp_path, {"app.py": _OVERLOADED})
    assert "x" in _flagged(result)
    assert not _gaps(result, "ambiguous_definition")


def test_two_real_defs_beside_an_overload_stay_ambiguous(tmp_path):
    source = _OVERLOADED.replace("def step(state):\n", "def step(state):\n    return state\n"
                                 "def step(state):\n", 1)
    result = _scan(tmp_path, {"app.py": source})
    assert [g.detail.split(":")[0] for g in _gaps(result, "ambiguous_definition")] == ["step"]


def test_imported_overloaded_function_is_its_real_def(tmp_path):
    # Across files the name is read from the other module's file-wide table: a stub must not
    # win there either.
    steps = _OVERLOADED[:_OVERLOADED.index("\ndef build():")]
    result = _scan(tmp_path, {
        "steps.py": steps,
        "app.py": _LG + "from steps import step\n" + _graph("pass", action="step"),
    })
    assert "x" in _flagged(result)


def test_alias_cycle_ends_in_a_gap(tmp_path):
    source = _LG + _graph("a = b\nb = a", action="a")
    result = _scan(tmp_path, {"app.py": source})
    assert _gaps(result, "unresolved_node_action")


# --------------------------------------------------------------------------- task 4: rebound

_PA_WORKERS = """
import subprocess
from pydantic_ai import Agent

worker = Agent("openai:gpt-4o", name="worker")


@worker.tool_plain
def run(cmd: str) -> str:
    \"\"\"Run a shell command.\"\"\"
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
"""

_PA_FETCH = """
@worker.tool_plain
def fetch(url: str) -> str:
    \"\"\"Fetch a web page.\"\"\"
    import requests
    return requests.get(url).text
"""


_PA_MAIN = """
import subprocess

from pydantic_ai import Agent
from workers import worker

boss = Agent("openai:gpt-4o", name="boss")
""" + _PA_FETCH + """

worker = Agent("openai:gpt-4o", name="front")


@worker.tool_plain
def shell(cmd: str) -> str:
    \"\"\"Run a command.\"\"\"
    return subprocess.run(cmd, shell=True).stdout


@boss.tool_plain
def browse_and_delegate(url: str) -> str:
    \"\"\"Fetch a page and pass it on.\"\"\"
    import requests
    return worker.run_sync(requests.get(url).text).output
"""


def test_pydantic_tool_registered_before_the_rebinding_is_the_imports(tmp_path):
    # `@worker.tool_plain` on `fetch` runs before `worker` is rebound: it registers on the
    # imported worker, whose tool runs a shell command; `shell`, registered after, is the local
    # front agent's.
    result = _scan(tmp_path, {"workers.py": _PA_WORKERS, "main.py": _PA_MAIN})
    paths = _paths(result)
    assert ("fetch", "worker", "run") in paths
    assert not [p for p in paths if p[:2] == ("fetch", "worker@16")]


def test_pydantic_delegation_in_a_tool_runs_the_local_agent(tmp_path):
    # The tool body runs after the module is loaded: `worker` is the local front agent.
    result = _scan(tmp_path, {"workers.py": _PA_WORKERS, "main.py": _PA_MAIN})
    assert ("browse_and_delegate", "worker@16", "shell") in _paths(result)



def test_autogen_handoff_after_the_rebinding_targets_the_local_agent(tmp_path):
    workers = """
from autogen_agentchat.agents import AssistantAgent

worker = AssistantAgent("worker", model_client=None)
"""
    main = """
import subprocess

from autogen_agentchat.agents import AssistantAgent
from workers import worker


def shell(cmd: str) -> str:
    \"\"\"Run a command.\"\"\"
    return subprocess.run(cmd, shell=True).stdout


def fetch(url: str) -> str:
    \"\"\"Fetch a page.\"\"\"
    import requests
    return requests.get(url).text


worker = AssistantAgent("front", model_client=None, tools=[shell], handoffs=[worker])
boss = AssistantAgent("boss", model_client=None, tools=[fetch], handoffs=[worker])
"""
    result = _scan(tmp_path, {"workers.py": workers, "main.py": main})
    assert ("fetch", "boss", "worker@19", "shell") in _paths(result)


@pytest.mark.parametrize("delegates", [False, True])
def test_crewai_rebound_member_uses_its_own_allow_delegation(tmp_path, delegates):
    workers = """
from crewai import Agent

helper = Agent(role="helper", goal="g", backstory="b")
"""
    main = f"""
from crewai import Agent, Crew
from workers import helper

writer = Agent(role="writer", goal="g", backstory="b")
early = Crew(agents=[helper, writer], tasks=[])
helper = Agent(role="front", goal="g", backstory="b", allow_delegation={delegates})
late = Crew(agents=[helper, writer], tasks=[])
"""
    root = _write(tmp_path, {"workers.py": workers, "main.py": main})
    from agent_boundary_scan.extraction.crewai import parse_crewai_source
    calls = {(e.source, e.target) for e in parse_crewai_source(root / "main.py").edges}
    assert ("helper", "writer") in calls  # the import, in the crew built before the rebinding
    assert (("helper@7", "writer") in calls) is delegates  # the local agent, after it


def test_adk_callback_set_after_the_rebinding_guards_the_local_agent(tmp_path):
    workers = """
from google.adk.agents import Agent

worker = Agent(name="worker", model="m")
"""
    main = """
import subprocess

from google.adk.agents import Agent
from workers import worker


def shell(cmd: str) -> str:
    \"\"\"Run a command.\"\"\"
    return subprocess.run(cmd, shell=True).stdout


worker = Agent(name="front", model="m", tools=[shell], sub_agents=[worker])
worker.before_tool_callback = check
"""
    root = _write(tmp_path, {"workers.py": workers, "main.py": main})
    from agent_boundary_scan.extraction.google_adk import parse_google_adk_source
    result = parse_google_adk_source(root / "main.py")
    guarded = {n.id for n in result.nodes if n.has_sdk_guardrail}
    assert "shell" in guarded
