"""Anthropic Python tool runners (roadmap Phase 5a; decisions D28, D29, D19, D21).

Expected behavior comes from the SDK's own semantics (anthropic-sdk-python c7000d8, read, not
executed): `tool_runner(tools=[...])` runs the matching tool for each tool call
(`lib/tools/_beta_runner.py`); `beta_tool(fn, name=...)` names the tool by `name`, else the function
(`_beta_functions.py`); `beta_agent_toolset_20260401(ctx)` returns the bash, read, write, edit,
glob and grep tools (`lib/tools/agent_toolset.py`); the memory, browser and computer toolsets are
classes to derive from; a dict tool is sent to the API as given.
"""

import pytest

from agent_boundary_scan.extraction import parse_python_source
from agent_boundary_scan.extraction.project import ProjectIndex
from agent_boundary_scan.extraction.sdk_runners import parse_sdk_runners_source
from agent_boundary_scan.graph.classify import classify_node
from agent_boundary_scan.ir import Capability, EdgeKind, NodeKind, SourceCategory
from agent_boundary_scan.pipeline import scan_path

_HEAD = "import subprocess\nimport anthropic\nfrom anthropic import Anthropic, beta_tool\n"
_RUN = ('@beta_tool\ndef run(cmd: str) -> str:\n    """Run."""\n'
        '    return subprocess.run(cmd, shell=True).stdout\n')


def _extract(tmp_path, src, name="agent.py"):
    path = tmp_path / name
    path.write_text(src, encoding="utf-8")
    return parse_sdk_runners_source(path)


def _project(tmp_path, files, main="agent.py"):
    for rel, src in files.items():
        (tmp_path / rel).write_text(src, encoding="utf-8")
    index = ProjectIndex(tmp_path, sorted(tmp_path.rglob("*.py")))
    return parse_python_source(tmp_path / main, index)


def _nodes(result):
    return {n.id: n for n in result.nodes}


def _delegations(result):
    return sorted((e.source, e.target) for e in result.edges if e.kind is EdgeKind.DELEGATION)


def _kinds(result):
    return sorted(u.kind for u in result.unresolved)


def _runner(tools, fn="main"):
    return (f"def {fn}():\n    client = Anthropic()\n"
            f"    return client.beta.messages.tool_runner(model='m', max_tokens=1, "
            f"messages=[], tools={tools})\n")


# --------------------------------------------------------------------------- agents


def test_a_runner_is_an_agent_named_by_its_function(tmp_path):
    result = _extract(tmp_path, _HEAD + _RUN + _runner("[run]"))
    agent = _nodes(result)["main"]
    assert agent.kind is NodeKind.AGENT and agent.name_is_locator
    assert agent.provenance.origin == "sdk_runner"
    assert _delegations(result) == [("main", "run")]
    assert any(c.qualified_name == "subprocess.run" and c.tainted
               for c in _nodes(result)["run"].detected_calls)


def test_the_sessions_runner_and_a_module_level_runner(tmp_path):
    src = _HEAD + _RUN + ("client = Anthropic()\n"
                          "r = client.beta.sessions.events.tool_runner('s', tools=[run])\n")
    result = _extract(tmp_path, src)
    assert _delegations(result) == [("tool_runner@9", "run")]


def test_two_runners_in_one_function_are_two_agents(tmp_path):
    src = _HEAD + _RUN + ("def main(c):\n    c.beta.messages.tool_runner(tools=[run])\n"
                          "    c.beta.messages.tool_runner(tools=[run])\n")
    assert _delegations(_extract(tmp_path, src)) == [("main", "run"), ("main@10", "run")]


def test_a_runner_in_a_function_named_like_its_tool(tmp_path):
    src = _HEAD + _RUN + _runner("[run]", fn="run_agent") + _runner("[run]", fn="run")
    result = _extract(tmp_path, src)
    assert _delegations(result) == [("run@13", "run"), ("run_agent", "run")]
    assert _nodes(result)["run"].kind is NodeKind.TOOL and _nodes(result)["run"].detected_calls


def test_a_tool_named_like_an_earlier_runners_agent(tmp_path):
    src = _HEAD + "from anthropic.lib.tools.agent_toolset import beta_bash_tool\n" + (
        _runner("[beta_bash_tool(ctx)]", fn="deploy")
        + "@beta_tool(name='deploy')\ndef ship(env: str) -> str:\n"
        + "    return subprocess.run(['deploy', env]).stdout\n" + _runner("[ship]"))
    result = _extract(tmp_path, src)
    assert _delegations(result) == [("deploy", "beta_bash_tool"), ("main", "deploy@9")]
    assert _nodes(result)["deploy"].kind is NodeKind.AGENT
    assert _nodes(result)["deploy@9"].detected_calls


def test_a_runner_without_tools_is_not_an_agent(tmp_path):
    src = _HEAD + "def main(thread):\n    return thread.tool_runner(max_iterations=3)\n"
    result = _extract(tmp_path, src)
    assert result.nodes == [] and result.unresolved == []


def test_runner_options_spread_from_elsewhere_are_reported(tmp_path):
    src = _HEAD + "def main(c, opts):\n    return c.beta.messages.tool_runner(**opts)\n"
    assert _kinds(_extract(tmp_path, src)) == ["dynamic_tool_list"]


def test_a_file_without_the_sdk_is_not_read(tmp_path):
    src = "def main(c):\n    return c.tool_runner(tools=[f])\n"
    assert _extract(tmp_path, src).nodes == []


# --------------------------------------------------------------------------- function tools


def test_a_decorator_name_names_the_tool(tmp_path):
    src = _HEAD + ("@beta_tool(name='shell')\ndef run(cmd: str) -> str:\n"
                   "    return subprocess.run(cmd, shell=True).stdout\n" + _runner("[run]"))
    result = _extract(tmp_path, src)
    assert _delegations(result) == [("main", "shell")]
    assert _nodes(result)["shell"].detected_calls


@pytest.mark.parametrize("wrapped", ["beta_tool(run)", "anthropic.beta_tool(run, name='shell')",
                                     "beta_tool(func=run)"])
def test_a_wrapped_function_is_scanned(tmp_path, wrapped):
    src = _HEAD + "def run(cmd):\n    return subprocess.run(cmd, shell=True)\n" + _runner(
        f"[{wrapped}]")
    result = _extract(tmp_path, src)
    tool = "shell" if "name=" in wrapped else "run"
    assert _delegations(result) == [("main", tool)]
    assert _nodes(result)[tool].detected_calls


def test_a_tool_list_variable_splat_and_concatenation(tmp_path):
    src = _HEAD + _RUN + "def other(q):\n    return q\n" + (
        "TOOLS = [run]\n" + _runner("[*TOOLS] + [other]"))
    assert _delegations(_extract(tmp_path, src)) == [("main", "other"), ("main", "run")]


def test_a_tool_list_that_cannot_be_read_is_reported(tmp_path):
    src = _HEAD + "def main(c, tools):\n    return c.beta.messages.tool_runner(tools=tools)\n"
    assert _kinds(_extract(tmp_path, src)) == ["dynamic_tool_list"]


def test_a_tool_returned_by_a_local_function_is_reported(tmp_path):
    src = _HEAD + _RUN + "def make():\n    return run\n" + _runner("[make()]")
    assert _kinds(_extract(tmp_path, src)) == ["dynamic_tool_ref"]


def test_a_tool_from_another_package_is_named_without_a_body(tmp_path):
    src = _HEAD + "from vendor.tools import lookup\n" + _runner("[lookup]")
    result = _extract(tmp_path, src)
    assert _delegations(result) == [("main", "lookup")]
    assert _nodes(result)["lookup"].detected_calls == []


def test_a_decorated_tool_in_another_file_of_the_scan(tmp_path):
    tools = "import subprocess\nfrom anthropic import beta_tool\n" + (
        "@beta_tool(name='shell')\ndef run(cmd: str) -> str:\n"
        "    return subprocess.run(cmd, shell=True).stdout\n")
    main = "from anthropic import Anthropic\nfrom tools import run\n" + _runner("[run]")
    result = _project(tmp_path, {"tools.py": tools, "agent.py": main})
    node = _nodes(result)["shell"]
    assert node.provenance.file.endswith("tools.py") and node.detected_calls
    assert node.provenance.origin == "sdk_runner"


def test_no_schema_credit_for_a_beta_tool(tmp_path):  # D28: no Python type-hint credit
    src = _HEAD + ("from typing import Literal\n@beta_tool\n"
                   "def deploy(env: Literal['dev', 'prod']) -> str:\n"
                   "    return subprocess.run(['deploy', env]).stdout\n" + _runner("[deploy]"))
    node = _nodes(_extract(tmp_path, src))["deploy"]
    assert not node.has_allowlist_check and not node.has_rejection


# --------------------------------------------------------------------------- SDK tools (D28)


def _classified(result, node_id):
    node = _nodes(result)[node_id]
    classify_node(node)
    return node


def test_sdk_factory_tools_are_classified_by_name(tmp_path):
    src = _HEAD + ("from anthropic.lib.tools.agent_toolset import beta_bash_tool, "
                   "beta_write_tool, beta_grep_tool\n" + _runner(
                       "[beta_bash_tool(ctx), beta_write_tool(ctx), beta_grep_tool(ctx)]"))
    result = _extract(tmp_path, src)
    # The name table (MEDIUM), not only the LOW keyword heuristic, which also reads "bash".
    for tool, cap in [("beta_bash_tool", "CODE_EXEC"), ("beta_write_tool", "FILE_WRITE"),
                      ("beta_grep_tool", "FILE_READ")]:
        node = _classified(result, tool)
        assert f"tool-class:{tool} -> {cap}" in node.classification_evidence


def test_the_agent_toolset_is_its_six_tools(tmp_path):
    src = _HEAD + ("from anthropic.lib.tools.agent_toolset import beta_agent_toolset_20260401\n"
                   + _RUN + _runner("[*beta_agent_toolset_20260401(env), run]"))
    result = _extract(tmp_path, src)
    assert {t for _, t in _delegations(result)} == {
        "beta_bash_tool", "beta_read_tool", "beta_write_tool", "beta_edit_tool",
        "beta_glob_tool", "beta_grep_tool", "run",
    }
    assert result.unresolved == []


def test_a_memory_tool_held_in_a_variable(tmp_path):
    src = _HEAD + ("from anthropic.lib.tools import BetaLocalFilesystemMemoryTool\n"
                   "def main(c):\n    memory = BetaLocalFilesystemMemoryTool()\n"
                   "    return c.beta.messages.tool_runner(tools=[memory])\n")
    result = _extract(tmp_path, src)
    node = _classified(result, "BetaLocalFilesystemMemoryTool")
    assert Capability.FILE_WRITE in node.capabilities
    assert "tool-class:BetaLocalFilesystemMemoryTool -> FILE_WRITE" in node.classification_evidence


def test_a_variable_with_several_values_is_reported(tmp_path):
    src = _HEAD + ("from anthropic.lib.tools import BetaLocalFilesystemMemoryTool\n"
                   "def main(c, fast):\n    tool = BetaLocalFilesystemMemoryTool()\n"
                   "    if fast:\n        tool = Other()\n"
                   "    return c.beta.messages.tool_runner(tools=[tool])\n")
    result = _extract(tmp_path, src)
    assert [u.detail for u in result.unresolved] == ["tool: assigned several values"]


def test_a_variable_bound_by_with(tmp_path):
    src = _HEAD + ("from anthropic.lib.tools import BetaLocalFilesystemMemoryTool\n"
                   "def main(c):\n    with BetaLocalFilesystemMemoryTool() as memory:\n"
                   "        return c.beta.messages.tool_runner(tools=[memory])\n")
    assert _delegations(_extract(tmp_path, src)) == [("main", "BetaLocalFilesystemMemoryTool")]


_BROWSER = ("from anthropic.tools import BetaAbstractBrowserToolset20260801\n"
            "class CdpBrowser(BetaAbstractBrowserToolset20260801):\n"
            "    def navigate(self, context, input):\n        return None\n")


def test_a_browser_toolset_subclass_in_another_file(tmp_path):
    main = ("from anthropic import Anthropic\nfrom cdp_browser import CdpBrowser\n"
            "def main():\n    client = Anthropic()\n"
            "    browser = CdpBrowser(url_policy=None)\n"
            "    with browser:\n"
            "        return client.beta.messages.tool_runner(tools=[browser])\n")
    result = _project(tmp_path, {"cdp_browser.py": _BROWSER, "agent.py": main})
    assert _delegations(result) == [("main", "CdpBrowser")]
    node = _classified(result, "CdpBrowser")
    assert node.name == "BetaAbstractBrowserToolset20260801"
    assert node.source_category is SourceCategory.UNTRUSTED_EXTERNAL
    assert Capability.NETWORK_EGRESS in node.capabilities


def test_a_computer_toolset_subclass_of_a_subclass_with_confirm(tmp_path):
    src = _HEAD + ("from anthropic.tools import BetaAbstractComputerToolset20260801\n"
                   "class Base(BetaAbstractComputerToolset20260801):\n    pass\n"
                   "class Vnc(Base):\n    pass\n" + _runner("[Vnc(confirm=ask)]"))
    result = _extract(tmp_path, src)
    node = _classified(result, "Vnc")
    assert Capability.CODE_EXEC in node.capabilities
    assert node.source_category is SourceCategory.UNTRUSTED_EXTERNAL
    assert _kinds(result) == ["conditional_approval"]


def test_a_builtin_function_tool_subclass_has_its_call_scanned(tmp_path):
    src = _HEAD + ("from anthropic.lib.tools import BetaBuiltinFunctionTool\n"
                   "class Shell(BetaBuiltinFunctionTool):\n"
                   "    def to_dict(self):\n        return {}\n"
                   "    def call(self, input):\n"
                   "        return subprocess.run(input['cmd'], shell=True)\n"
                   + _runner("[Shell()]"))
    node = _nodes(_extract(tmp_path, src))["Shell"]
    assert any(c.qualified_name == "subprocess.run" and c.tainted for c in node.detected_calls)


def test_a_runnable_toolset_subclass_inherits_call_from_another_file(tmp_path):
    stubs = ("import subprocess\nfrom anthropic.lib.tools import BetaRunnableToolset\n"
             "class ShellToolset(BetaRunnableToolset):\n"
             "    def call(self, context, name, input):\n"
             "        return subprocess.run(input['cmd'], shell=True)\n")
    main = ("from anthropic import Anthropic\nfrom stubs import ShellToolset\n"
            "class Closing(ShellToolset):\n    def close(self):\n        pass\n"
            + _runner("[Closing()]"))
    result = _project(tmp_path, {"stubs.py": stubs, "agent.py": main})
    node = _nodes(result)["Closing"]
    assert node.provenance.file.endswith("stubs.py")
    assert any(c.qualified_name == "subprocess.run" and c.tainted for c in node.detected_calls)


def test_a_local_class_that_is_not_an_sdk_tool_is_reported(tmp_path):
    src = _HEAD + "class Helper:\n    pass\n" + _runner("[Helper()]")
    assert _kinds(_extract(tmp_path, src)) == ["dynamic_tool_ref"]


@pytest.mark.parametrize("tools", [
    "[mcp_tool(t, session)]",
    "[*[mcp_tool(t, session) for t in listed.tools], other]",
])
def test_mcp_tools_are_an_external_toolset(tmp_path, tools):
    src = _HEAD + "from anthropic.lib.tools.mcp import mcp_tool\nfrom vendor import other\n" + (
        _runner(tools))
    assert _kinds(_extract(tmp_path, src)) == ["external_toolset"]


def test_mcp_tools_through_a_variable(tmp_path):  # the SDK's own example
    src = _HEAD + ("from anthropic.lib.tools.mcp import async_mcp_tool\n"
                   "def main(c, listed, s):\n"
                   "    tools = [async_mcp_tool(t, s) for t in listed.tools]\n"
                   "    return c.beta.messages.tool_runner(tools=tools)\n")
    assert _kinds(_extract(tmp_path, src)) == ["external_toolset"]


# --------------------------------------------------------------------------- dict tools (D29)


@pytest.mark.parametrize(("tool", "cap", "source"), [
    ("web_search_20250305", None, True),
    ("web_fetch_20250910", Capability.NETWORK_EGRESS, True),
    ("code_execution_20250825", Capability.CODE_EXEC, False),
    ("bash_20250124", Capability.CODE_EXEC, False),
    ("text_editor_20250728", Capability.FILE_WRITE, False),
    ("computer_20250124", Capability.CODE_EXEC, True),
    ("memory_20250818", Capability.FILE_WRITE, False),
])
def test_an_api_tool_type_is_classified_by_family(tmp_path, tool, cap, source):
    src = _HEAD + _runner(f"[{{'type': '{tool}', 'name': 'x'}}]")
    node = _classified(_extract(tmp_path, src), f"api:{tool}")
    if cap is not None:  # from the type table, not only a keyword in the name
        assert f"tool-type:{tool} -> {cap.value}" in node.classification_evidence
    else:
        assert node.capabilities == [Capability.READ_ONLY_QUERY]
    assert (node.source_category is SourceCategory.UNTRUSTED_EXTERNAL) is source


def test_an_mcp_toolset_dict_is_external_and_a_custom_schema_is_client_implemented(tmp_path):
    src = _HEAD + _runner("[{'type': 'mcp_toolset', 'mcp_server_name': 's'}, "
                          "{'name': 'lookup', 'input_schema': {}}, "
                          "{'type': 'function', 'function': {'name': 'f'}}, "
                          "{'type': 'custom', 'name': 'c', 'input_schema': {}}]")
    result = _extract(tmp_path, src)
    assert _kinds(result) == ["client_implemented_tool"] * 3 + ["external_toolset"]
    assert _delegations(result) == []


def test_a_user_function_named_like_an_api_type_is_not_classified_by_it(tmp_path):
    src = _HEAD + "@beta_tool\ndef web_search(q: str) -> str:\n    return q\n" + _runner(
        "[web_search]")
    node = _classified(_extract(tmp_path, src), "web_search")
    assert not any(e.startswith("tool-") for e in node.classification_evidence)


# --------------------------------------------------------------------------- end to end


def test_a_fetched_page_reaches_a_shell_through_the_runner(tmp_path):
    src = _HEAD + "import requests\n" + _RUN + (
        "@beta_tool\ndef fetch(url: str) -> str:\n    return requests.get(url).text\n"
        + _runner("[fetch, run]"))
    (tmp_path / "agent.py").write_text(src, encoding="utf-8")
    findings = {(f.rule_id, f.sink_id) for f in scan_path(tmp_path).findings}
    assert ("confused-deputy", "run") in findings
