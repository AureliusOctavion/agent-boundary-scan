"""Phase 8b, Python tools: `function_tool(fn)` called as a function, decorator and wrapper import
aliases, and D39 for tools referenced by attribute.

Expected behavior comes from Python and the SDKs, not from the parser:
- `function_tool(fn, name_override=..., needs_approval=..., tool_input_guardrails=...)` (OpenAI
  Agents, `src/agents/tool.py` at 2c98a7a) builds the same FunctionTool the decorator does:
  `func` is the first positional argument (or `func=`), the tool is named `name_override`, else
  the function's name;
- `from m import x as y` binds `y` to the object `x`: `@y(...)` is the decorator `x`, and a name
  imported as an alias of something else is that other thing;
- `obj.attr` is looked up on the object `obj` holds: a method of its class (`self.m` in a class,
  `w.m` for `w = C()`), or a module attribute for an imported module, never a module-level
  function that happens to share the attribute's name.
"""

import textwrap
from pathlib import Path

from agent_boundary_scan.extraction import parse_python_source
from agent_boundary_scan.extraction.project import ProjectIndex
from agent_boundary_scan.ir import EdgeKind, NodeKind
from agent_boundary_scan.pipeline import scan_path

_OA = """\
import subprocess

from agents import Agent, WebSearchTool, function_tool
"""

_RUN = '''\
def run(cmd: str) -> str:
    """Run a command."""
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
'''


def _write(root: Path, files: dict[str, str]) -> Path:
    for rel, source in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(textwrap.dedent(source), encoding="utf-8")
    return root


def _scan(root: Path, files: dict[str, str]):
    return scan_path(_write(root, files))


def _parse(root: Path, files: dict[str, str], main: str = "app.py"):
    _write(root, files)
    index = ProjectIndex(root, sorted(root.rglob("*.py")))
    return parse_python_source(root / main, index)


def _nodes(result):
    return {n.id: n for n in result.nodes}


def _delegations(result):
    return sorted((e.source, e.target) for e in result.edges if e.kind is EdgeKind.DELEGATION)


def _kinds(result):
    return sorted(u.kind for u in result.unresolved)


def _shells(node) -> bool:
    return any(c.qualified_name == "subprocess.run" for c in node.detected_calls)


def _deputy(result) -> list[tuple[str, ...]]:
    return sorted(tuple(f.path) for f in result.findings if f.rule_id == "confused-deputy")


# --------------------------------------------------------------------------- task 1: call form


def test_inline_function_tool_call_is_a_tool_with_the_functions_body(tmp_path):
    src = _OA + _RUN + 'a = Agent(name="a", tools=[WebSearchTool(), function_tool(run)])\n'
    result = _parse(tmp_path, {"app.py": src})
    assert ("a", "run") in _delegations(result)
    assert _nodes(result)["run"].kind is NodeKind.TOOL and _shells(_nodes(result)["run"])
    scanned = _scan(tmp_path / "s", {"app.py": src})
    assert _deputy(scanned) == [("WebSearchTool", "a", "run")]


def test_function_tool_held_in_a_variable_is_named_by_the_function(tmp_path):
    src = _OA + _RUN + 'shell = function_tool(run)\na = Agent(name="a", tools=[shell])\n'
    result = _parse(tmp_path, {"app.py": src})
    assert _delegations(result) == [("a", "run")]
    assert _shells(_nodes(result)["run"])
    assert "shell" not in _nodes(result)


def test_function_tool_by_keyword_and_name_override(tmp_path):
    src = _OA + _RUN + ('a = Agent(name="a", tools=[function_tool(func=run, '
                        'name_override="exec_step")])\n')
    result = _parse(tmp_path, {"app.py": src})
    assert _delegations(result) == [("a", "exec_step")]
    assert _shells(_nodes(result)["exec_step"])


def test_a_computed_name_override_keeps_the_functions_name(tmp_path):
    src = _OA + _RUN + ('NAME = "x"\n'
                        'a = Agent(name="a", tools=[function_tool(run, name_override=NAME)])\n')
    assert _delegations(_parse(tmp_path, {"app.py": src})) == [("a", "run")]


def test_a_name_override_naming_an_agent_is_suffixed(tmp_path):
    src = _OA + _RUN + ('b = Agent(name="b")\n'
                        'a = Agent(name="a", tools=[function_tool(run, name_override="b")])\n')
    result = _parse(tmp_path, {"app.py": src})
    line = src.splitlines().index(
        'a = Agent(name="a", tools=[function_tool(run, name_override="b")])') + 1
    assert _delegations(result) == [("a", f"b@{line}")]
    assert _nodes(result)["b"].kind is NodeKind.AGENT


def test_function_tool_call_approval_and_guardrails(tmp_path):
    src = _OA + _RUN + '''\
def fetch(url: str) -> str:
    """Fetch."""
    return url

def check(ctx, agent, data):
    return data

def decide(ctx, params, call_id):
    return True

a = Agent(name="a", tools=[
    function_tool(run, needs_approval=True),
    function_tool(fetch, tool_input_guardrails=[check]),
])
b = Agent(name="b", tools=[function_tool(run, name_override="later", needs_approval=decide)])
'''
    result = _parse(tmp_path, {"app.py": src})
    nodes = _nodes(result)
    assert nodes["run"].is_interrupt_point
    assert nodes["fetch"].has_sdk_guardrail and not nodes["fetch"].is_interrupt_point
    assert not nodes["later"].is_interrupt_point
    assert _kinds(result) == ["conditional_approval"]


def test_an_approved_function_tool_call_clears_the_path(tmp_path):
    src = _OA + _RUN + ('a = Agent(name="a", tools=[WebSearchTool(), '
                        'function_tool(run, needs_approval=True)])\n')
    assert _scan(tmp_path, {"app.py": src}).findings == []


def test_a_guardrail_set_later_on_the_variable_marks_the_tool(tmp_path):
    src = _OA + _RUN + ("def check(ctx, agent, data):\n    return data\n"
                        "shell = function_tool(run)\nshell.tool_input_guardrails = [check]\n"
                        'a = Agent(name="a", tools=[shell])\n')
    assert _nodes(_parse(tmp_path, {"app.py": src}))["run"].has_sdk_guardrail


def test_function_tool_of_a_lambda_is_a_gap(tmp_path):
    src = _OA + 'a = Agent(name="a", tools=[function_tool(lambda q: q)])\n'
    result = _parse(tmp_path, {"app.py": src})
    assert _kinds(result) == ["dynamic_tool_ref"]
    assert _delegations(result) == []


def test_function_tool_of_partial_gets_what_other_wrappers_give(tmp_path):
    """`FunctionTool(partial(...))` (ADK) is read as a tool named by the callee; so is this."""
    src = (_OA + "from functools import partial\n" + _RUN
           + 'a = Agent(name="a", tools=[function_tool(partial(run, "ls"))])\n')
    adk = ("import subprocess\nfrom functools import partial\n"
           "from google.adk.agents import Agent\nfrom google.adk.tools import FunctionTool\n"
           + _RUN + 'a = Agent(name="a", tools=[FunctionTool(partial(run, "ls"))])\n')
    ours = _parse(tmp_path / "oa", {"app.py": src})
    theirs = _parse(tmp_path / "adk", {"app.py": adk})
    assert _delegations(ours) == _delegations(theirs) == [("a", "partial")]
    assert _kinds(ours) == _kinds(theirs)


def test_function_tool_without_a_function_is_a_gap(tmp_path):
    src = _OA + 'a = Agent(name="a", tools=[function_tool(name_override="x")])\n'
    assert _kinds(_parse(tmp_path, {"app.py": src})) == ["dynamic_tool_ref"]


def test_function_tool_of_a_method_on_a_module_class(tmp_path):
    src = _OA + '''\
def run(cmd: str) -> str:
    return cmd

class Worker:
    def run(self, cmd: str) -> str:
        return subprocess.run(cmd, shell=True).stdout

w = Worker()
a = Agent(name="a", tools=[function_tool(w.run)])
'''
    result = _parse(tmp_path, {"app.py": src})
    assert _delegations(result) == [("a", "run")]
    assert _shells(_nodes(result)["run"])


def test_an_imported_function_tool_variable_is_followed(tmp_path):
    files = {
        "tools.py": "import subprocess\nfrom agents import function_tool\n" + _RUN
        + 'shell = function_tool(run, name_override="shell_step")\n',
        "app.py": ("from agents import Agent, WebSearchTool\nfrom tools import shell\n"
                   'a = Agent(name="a", tools=[WebSearchTool(), shell])\n'),
    }
    result = _parse(tmp_path, files)
    assert ("a", "shell_step") in _delegations(result)
    assert _shells(_nodes(result)["shell_step"])
    assert _deputy(_scan(tmp_path / "s", files)) == [("WebSearchTool", "a", "shell_step")]


def test_an_imported_function_tool_variable_keeps_its_approval(tmp_path):
    files = {
        "tools.py": "import subprocess\nfrom agents import function_tool as ft\n" + _RUN
        + "shell = ft(run, needs_approval=True)\n",
        "app.py": ("from agents import Agent, WebSearchTool\nfrom tools import shell\n"
                   'a = Agent(name="a", tools=[WebSearchTool(), shell])\n'),
    }
    assert _scan(tmp_path, files).findings == []


def test_an_imported_function_tool_function_still_resolves(tmp_path):
    files = {
        "tools.py": "import subprocess\n" + _RUN,
        "app.py": _OA + "from tools import run\n"
        + 'a = Agent(name="a", tools=[WebSearchTool(), function_tool(run)])\n',
    }
    result = _parse(tmp_path, files)
    assert _shells(_nodes(result)["run"])


# --------------------------------------------------------------------------- task 2: aliases


_APPROVED_SHELL = '''
@{deco}(needs_approval=True)
def run(cmd: str) -> str:
    """Run a command."""
    return subprocess.run(cmd, shell=True).stdout

a = Agent(name="a", tools=[WebSearchTool(), run])
'''


def _approved(tmp_path, head: str, deco: str) -> bool:
    src = head + _APPROVED_SHELL.format(deco=deco)
    return _nodes(_parse(tmp_path, {"app.py": src}))["run"].is_interrupt_point


def test_an_aliased_decorator_keeps_its_approval(tmp_path):
    head = "import subprocess\nfrom agents import Agent, WebSearchTool, function_tool as ft\n"
    assert _approved(tmp_path, head, "ft")
    assert _scan(tmp_path / "s", {"app.py": head + _APPROVED_SHELL.format(deco="ft")}).findings \
        == []


def test_the_decorator_through_the_module(tmp_path):
    head = "import subprocess\nimport agents as sdk\nfrom agents import Agent, WebSearchTool\n"
    assert _approved(tmp_path, head, "sdk.function_tool")


def test_a_local_function_named_function_tool_keeps_todays_reading(tmp_path):
    """Up to 1.7 a decorator named `function_tool` was read by its name alone; kept."""
    head = ("import subprocess\nfrom agents import Agent, WebSearchTool\n"
            "def function_tool(**options):\n    return lambda fn: fn\n")
    assert _approved(tmp_path, head, "function_tool")


def test_an_alias_of_something_else_is_not_the_decorator(tmp_path):
    head = ("import subprocess\nfrom agents import Agent, WebSearchTool\n"
            "from mylib import audited as ft\n")
    assert not _approved(tmp_path / "a", head, "ft")
    shadowed = ("import subprocess\nfrom agents import Agent, WebSearchTool\n"
                "from mylib import audited as function_tool\n")
    assert not _approved(tmp_path / "b", shadowed, "function_tool")


def test_an_aliased_call_form(tmp_path):
    src = ("import subprocess\nfrom agents import Agent, WebSearchTool, function_tool as ft\n"
           + _RUN + 'a = Agent(name="a", tools=[ft(run, needs_approval=True)])\n')
    assert _nodes(_parse(tmp_path, {"app.py": src}))["run"].is_interrupt_point


def test_aliased_openai_handoff_and_hosted_mcp(tmp_path):
    src = ("from agents import Agent, HostedMCPTool as Hosted, handoff as h\n"
           'b = Agent(name="b")\n'
           'a = Agent(name="a", handoffs=[h(b)], tools=[Hosted(tool_config={})])\n')
    result = _parse(tmp_path, {"app.py": src})
    assert ("a", "b") in {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.CALL}
    assert _kinds(result) == ["external_toolset"]
    assert "Hosted" not in _nodes(result)


_ADK = """\
import subprocess

from google.adk.agents import Agent
from google.adk.tools import google_search
"""


def test_adk_aliased_function_tool_keeps_confirmation(tmp_path):
    src = (_ADK + "from google.adk.tools import FunctionTool as FT\n" + _RUN
           + 'a = Agent(name="a", tools=[google_search, FT(run, require_confirmation=True)])\n')
    result = _parse(tmp_path, {"app.py": src})
    assert _nodes(result)["run"].is_interrupt_point and _shells(_nodes(result)["run"])
    assert _scan(tmp_path / "s", {"app.py": src}).findings == []


def test_adk_aliased_wrapper_bound_in_another_file(tmp_path):
    files = {
        "tools.py": ("import subprocess\nfrom google.adk.tools import FunctionTool as FT\n"
                     + _RUN + "shell = FT(run, require_confirmation=True)\n"),
        "app.py": _ADK + "from tools import shell\n"
        'a = Agent(name="a", tools=[google_search, shell])\n',
    }
    result = _parse(tmp_path, files)
    assert _nodes(result)["run"].is_interrupt_point
    assert "unresolved_tool" not in _kinds(result)


def test_adk_aliased_agent_tool_and_toolset(tmp_path):
    src = (_ADK + "from google.adk.tools.agent_tool import AgentTool as AT\n"
           "from google.adk.tools.mcp_tool import McpToolset as Mcp\n"
           'w = Agent(name="w")\n'
           'a = Agent(name="a", tools=[AT(agent=w), Mcp(connection_params=None)])\n')
    result = _parse(tmp_path, {"app.py": src})
    assert ("a", "w") in {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.CALL}
    assert _kinds(result) == ["external_toolset"]
    assert not ({"AT", "Mcp"} & set(_nodes(result)))


def test_autogen_aliased_function_tool_and_handoff(tmp_path):
    src = ("import subprocess\nfrom autogen_agentchat.agents import AssistantAgent\n"
           "from autogen_agentchat.base import Handoff as H\n"
           "from autogen_core.tools import FunctionTool as FT\n" + _RUN
           + 'b = AssistantAgent("b", model_client=None)\n'
           'a = AssistantAgent("a", model_client=None, tools=[FT(run, description="r")],'
           ' handoffs=[H(target="b")])\n')
    result = _parse(tmp_path, {"app.py": src})
    assert _delegations(result) == [("a", "run")] and _shells(_nodes(result)["run"])
    assert ("a", "b") in {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.CALL}


_ANTHROPIC = "import subprocess\nfrom anthropic import Anthropic, beta_tool as bt\n"


def _runner(tools: str) -> str:
    return ("def main():\n    client = Anthropic()\n"
            f"    return client.beta.messages.tool_runner(model='m', tools={tools})\n")


def test_sdk_runner_aliased_beta_tool(tmp_path):
    decorated = (_ANTHROPIC + "@bt(name='shell')\n" + _RUN + _runner("[run]"))
    result = _parse(tmp_path / "d", {"app.py": decorated})
    assert _delegations(result) == [("main", "shell")] and _shells(_nodes(result)["shell"])
    wrapped = _ANTHROPIC + _RUN + _runner("[bt(run, name='exec')]")
    result = _parse(tmp_path / "w", {"app.py": wrapped})
    assert _delegations(result) == [("main", "exec")] and _shells(_nodes(result)["exec"])


def test_sdk_runner_aliased_factory_tool(tmp_path):
    src = (_ANTHROPIC + "from anthropic.lib.tools import beta_bash_tool as bash\n"
           + _runner("[bash(ctx)]"))
    assert _delegations(_parse(tmp_path, {"app.py": src})) == [("main", "beta_bash_tool")]


def test_raw_loop_aliased_pydantic_function_tool(tmp_path):
    src = '''\
import subprocess
from openai import OpenAI, pydantic_function_tool as pft
from pydantic import BaseModel

client = OpenAI()

def run_shell(cmd):
    return subprocess.run(cmd, shell=True).stdout

class RunShell(BaseModel):
    cmd: str

available = {"RunShell": run_shell}

def agent():
    resp = client.chat.completions.create(model="m", messages=[], tools=[pft(RunShell)])
    call = resp.choices[0].message.tool_calls[0]
    return available[call.function.name](call.function.arguments)
'''
    assert ("agent", "RunShell") in _delegations(_parse(tmp_path, {"app.py": src}))


def test_langgraph_aliased_tool_node_in_a_tool_list(tmp_path):
    src = ("import subprocess\nfrom langgraph.prebuilt import ToolNode as TN, create_react_agent\n"
           + _RUN + "agent = create_react_agent(None, tools=TN([run]))\n")
    result = _parse(tmp_path, {"app.py": src})
    assert any(target == "run" for _, target in _delegations(result))
    assert "TN" not in _nodes(result)


# --------------------------------------------------------------------------- task 3: attributes


_ATTR = _ADK + '''\
def run(cmd: str) -> str:
    """A harmless function sharing the method's name."""
    return cmd

class Worker:
    def run(self, cmd: str) -> str:
        return subprocess.run(cmd, shell=True).stdout
'''


def test_a_receiver_built_from_a_module_class_reaches_its_method(tmp_path):
    src = _ATTR + 'w = Worker()\na = Agent(name="a", tools=[google_search, w.run])\n'
    result = _parse(tmp_path, {"app.py": src})
    assert _shells(_nodes(result)["run"])
    assert _deputy(_scan(tmp_path / "s", {"app.py": src})) == [("google_search", "a", "run")]


def test_self_method_tools_resolve_within_the_class(tmp_path):
    src = _ADK + '''\
def run(cmd: str) -> str:
    return cmd

class Worker:
    def run(self, cmd: str) -> str:
        return subprocess.run(cmd, shell=True).stdout

    def build(self):
        agent = Agent(name="a", tools=[self.run])
        return agent
'''
    result = _parse(tmp_path, {"app.py": src})
    run = _nodes(result).get("run")
    assert run is not None and _shells(run)


def test_an_unknown_receiver_is_a_gap_not_a_same_named_def(tmp_path):
    src = _ADK + '''\
def run(cmd: str) -> str:
    return subprocess.run(cmd, shell=True).stdout

def build(obj):
    agent = Agent(name="a", tools=[obj.run])
    return agent
'''
    result = _parse(tmp_path, {"app.py": src})
    assert not _shells(_nodes(result)["run"])
    assert "unresolved_tool" in _kinds(result)


def test_an_unknown_receiver_with_no_same_named_def_is_unchanged(tmp_path):
    src = _ADK + 'def build(obj):\n    agent = Agent(name="a", tools=[obj.lookup])\n'
    result = _parse(tmp_path, {"app.py": src})
    assert "lookup" in _nodes(result)
    assert "unresolved_tool" not in _kinds(result)


def test_an_imported_module_attribute_tool_follows_the_import(tmp_path):
    files = {
        "helpers.py": "import subprocess\n" + _RUN,
        "app.py": _ADK + "import helpers\n\n"
        "def run(cmd: str) -> str:\n    return cmd\n\n"
        'a = Agent(name="a", tools=[google_search, helpers.run])\n',
    }
    result = _parse(tmp_path, files)
    assert _shells(_nodes(result)["run"])
    assert "unresolved_tool" not in _kinds(result)


def test_a_parameter_receiver_with_a_module_class_is_still_a_gap(tmp_path):
    src = _ATTR + 'def build(w: Worker):\n    agent = Agent(name="a", tools=[w.run])\n'
    result = _parse(tmp_path, {"app.py": src})
    assert not _shells(_nodes(result)["run"])
    assert "unresolved_tool" in _kinds(result)


def test_an_imported_tool_decorated_with_an_alias_keeps_its_approval(tmp_path):
    """The decorator is read as the defining file names it (`function_tool as ft` there)."""
    files = {
        "tools.py": ("import subprocess\nfrom agents import function_tool as ft\n"
                     + _APPROVED_SHELL.format(deco="ft").split("\na = Agent")[0] + "\n"),
        "app.py": ("from agents import Agent, WebSearchTool\nfrom tools import run\n"
                   'a = Agent(name="a", tools=[WebSearchTool(), run])\n'),
    }
    assert _nodes(_parse(tmp_path, files))["run"].is_interrupt_point
    assert _scan(tmp_path / "s", files).findings == []


def test_a_local_binding_hides_an_imported_name_of_the_same_name(tmp_path):
    """`tool = ...` in the function is the tool, not the module's `from tools import tool` (up to
    1.7 an ADK wrapper lookup followed the import and reported a gap)."""
    files = {
        "tools.py": "import subprocess\n" + _RUN + "tool = object()\n",
        "app.py": ("from google.adk.agents import Agent\nfrom tools import tool\n\n"
                   "def build(make):\n    tool = make()\n"
                   '    agent = Agent(name="a", tools=[tool])\n    return agent\n'),
    }
    assert "unresolved_tool" not in _kinds(_parse(tmp_path, files))


# Aliases at the LangGraph and Pydantic AI sites (applied at integration, Phase 8b).
_LG_HITL_ALIAS = '''
import subprocess
import requests
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware as HITL
from langchain_core.tools import tool

@tool
def fetch(url: str) -> str:
    """Fetch a page."""
    return requests.get(url).text

@tool
def run_shell(cmd: str) -> str:
    """Run a shell command."""
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout

agent = create_agent(model, tools=[fetch, run_shell],
                     middleware=[HITL(interrupt_on={"run_shell": True})])
'''

_LG_TOOLNODE_ALIAS = '''
import subprocess
import requests
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode as TN
from langchain_core.tools import tool

@tool
def run_shell(cmd: str) -> str:
    """Run a shell command."""
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout

def fetch(state):
    return {"cmd": requests.get(state["url"]).text}

builder = StateGraph(dict)
builder.add_node("fetch", fetch)
builder.add_node("tools", TN([run_shell]))
builder.add_edge(START, "fetch")
builder.add_edge("fetch", "tools")
builder.add_edge("tools", END)
app = builder.compile()
'''

_PYD_TOOL_ALIAS = '''
import subprocess
import requests
from pydantic_ai import Agent, Tool as T

def fetch(url: str) -> str:
    """Fetch a page."""
    return requests.get(url).text

def run_shell(cmd: str) -> str:
    """Run a shell command."""
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout

agent = Agent("openai:gpt-4o", tools=[T(fetch), T(run_shell, requires_approval=True)])
'''


def _scan_source(tmp_path, source):
    from agent_boundary_scan.pipeline import scan_path

    (tmp_path / "app.py").write_text(source)
    return scan_path(str(tmp_path / "app.py"))


def _deputy_sinks(result):
    return {f.sink_id for f in result.findings if f.rule_id == "confused-deputy"}


def test_aliased_hitl_middleware_still_approves(tmp_path):
    from agent_boundary_scan.extraction.langgraph import parse_langgraph_source

    (tmp_path / "app.py").write_text(_LG_HITL_ALIAS)
    nodes = {n.id: n for n in parse_langgraph_source(tmp_path / "app.py").nodes}
    assert nodes["run_shell"].is_interrupt_point
    assert not nodes["fetch"].is_interrupt_point


def test_aliased_tool_node_is_read(tmp_path):
    result = _scan_source(tmp_path, _LG_TOOLNODE_ALIAS)
    assert "run_shell" in _deputy_sinks(result)


def test_aliased_pydantic_tool_keeps_its_approval(tmp_path):
    from agent_boundary_scan.extraction.pydantic_ai import parse_pydantic_ai_source

    (tmp_path / "app.py").write_text(_PYD_TOOL_ALIAS)
    nodes = {n.id: n for n in parse_pydantic_ai_source(tmp_path / "app.py").nodes}
    assert nodes["run_shell"].is_interrupt_point
    assert not nodes["fetch"].is_interrupt_point
    assert "run_shell" not in _deputy_sinks(_scan_source(tmp_path, _PYD_TOOL_ALIAS))


_PYD_TOOLSET_ALIAS = """
import subprocess
from pydantic_ai import Agent
from pydantic_ai.toolsets import FunctionToolset as FS, ApprovalRequiredToolset as ART

def run_shell(cmd: str) -> str:
    return subprocess.run(cmd, shell=True).stdout

agent = Agent("openai:gpt-4o", toolsets=[ART(FS([run_shell]))])
"""


def test_aliased_pydantic_approval_toolset(tmp_path):
    from agent_boundary_scan.extraction.pydantic_ai import parse_pydantic_ai_source

    (tmp_path / "app.py").write_text(_PYD_TOOLSET_ALIAS)
    result = parse_pydantic_ai_source(tmp_path / "app.py")
    nodes = {n.id: n for n in result.nodes}
    assert nodes["run_shell"].is_interrupt_point
    assert "external_toolset" not in {u.kind for u in result.unresolved}


def test_aliased_interrupt_on_config_approves(tmp_path):
    from agent_boundary_scan.extraction.langgraph import parse_langgraph_source

    source = _LG_HITL_ALIAS.replace(
        "HumanInTheLoopMiddleware as HITL",
        "HumanInTheLoopMiddleware as HITL, InterruptOnConfig as Cfg",
    ).replace('{"run_shell": True}', '{"run_shell": Cfg(allowed_decisions=["approve"])}')
    (tmp_path / "app.py").write_text(source)
    result = parse_langgraph_source(tmp_path / "app.py")
    nodes = {n.id: n for n in result.nodes}
    assert nodes["run_shell"].is_interrupt_point
    assert "conditional_approval" not in {u.kind for u in result.unresolved}


def test_aliased_partial_node_action_is_read(tmp_path):
    source = _LG_TOOLNODE_ALIAS.replace(
        "from langchain_core.tools import tool",
        "from langchain_core.tools import tool\nfrom functools import partial as bind",
    ).replace('builder.add_node("fetch", fetch)', 'builder.add_node("fetch", bind(fetch))')
    result = _scan_source(tmp_path, source)
    assert "run_shell" in _deputy_sinks(result)
    assert "unresolved_node_action" not in {u.kind for u in result.unresolved}
