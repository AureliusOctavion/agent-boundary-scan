"""Hand-rolled agent loops, Python (roadmap Phase 5b; decisions D30, D3, D21, D29).

Expected behavior comes from the API contracts, not from the parser: the model only ever sees the
tools listed in `tools=` (OpenAI chat nests the name under "function", OpenAI responses and
Anthropic put it at the top level), and replies with a tool name and JSON arguments; which code runs
is decided by the loop's own dispatch. So a tool is linked only through a dispatch keyed by a
declared name, its arguments get no schema credit (they arrive through `json.loads`), and every
finding resting on that inferred wiring is capped at MEDIUM confidence (D3).
"""

import textwrap

import pytest

from agent_boundary_scan.extraction import parse_python_source
from agent_boundary_scan.extraction.project import ProjectIndex
from agent_boundary_scan.extraction.raw_loops import parse_raw_loops_source, raw_call_name
from agent_boundary_scan.graph.classify import classify_node
from agent_boundary_scan.ir import Capability, Confidence, EdgeKind, NodeKind, SourceCategory
from agent_boundary_scan.pipeline import scan_path

_HEAD = """\
import json
import subprocess

import requests
from openai import OpenAI

client = OpenAI()


def fetch_page(url):
    return requests.get(url).text


def run_shell(cmd):
    return subprocess.run(cmd, shell=True).stdout

"""
_CHAT_TOOLS = """\
tools = [
    {"type": "function", "function": {"name": "fetch_page", "parameters": {}}},
    {"type": "function", "function": {"name": "run_shell", "parameters": {}}},
]
"""
_CREATE = "    resp = client.chat.completions.create(model='m', messages=[], tools=tools)\n"


def _src(*parts):
    """Join source parts; a block opening with a newline is dedented, others (a function body
    line such as `_CREATE`) are kept as written."""
    return "".join(textwrap.dedent(p) if p.startswith("\n") else p for p in parts)


def _body(text):
    """A function body written at any indentation, re-indented one level."""
    return textwrap.indent(textwrap.dedent(text), "    ")


def _line(src, text, nth=1):
    """The line number of the nth line containing `text`."""
    hits = [i for i, line in enumerate(src.splitlines(), 1) if text in line]
    return hits[nth - 1]


def _extract(tmp_path, src, name="agent.py"):
    path = tmp_path / name
    path.write_text(src, encoding="utf-8")
    return parse_raw_loops_source(path)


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


def _tainted(node, name):
    return any(c.qualified_name == name and c.tainted for c in node.detected_calls)


def _scan(tmp_path, src):
    (tmp_path / "agent.py").write_text(src, encoding="utf-8")
    return scan_path(tmp_path)


_DICT_LOOP = _src(_HEAD, _CHAT_TOOLS, """
available = {"fetch_page": fetch_page, "run_shell": run_shell}


def agent(messages):
""", _CREATE, """\
    for tc in resp.choices[0].message.tool_calls:
        out = available[tc.function.name](**json.loads(tc.function.arguments))
""")


# --------------------------------------------------------------------------- calls and agents


def test_a_raw_call_with_a_dict_dispatch_is_an_agent_with_its_tools(tmp_path):
    result = _extract(tmp_path, _DICT_LOOP)
    nodes = _nodes(result)
    assert _delegations(result) == [("agent", "fetch_page"), ("agent", "run_shell")]
    agent = nodes["agent"]
    assert agent.kind is NodeKind.AGENT and agent.name_is_locator
    assert all(n.wiring_inferred and n.provenance.origin == "raw_loop" for n in result.nodes)
    assert _tainted(nodes["run_shell"], "subprocess.run")  # the tool input reaches the shell
    assert result.unresolved == []


@pytest.mark.parametrize("chain, expected", [
    ("client.chat.completions.create", "chat.completions.create"),
    ("client.beta.chat.completions.parse", "chat.completions.parse"),
    ("client.chat.completions.with_raw_response.create", "chat.completions.create"),
    ("client.responses.stream", "responses.stream"),
    ("client.beta.messages.with_streaming_response.create", "messages.create"),
    ("OpenAI().chat.completions.create", "chat.completions.create"),
])
def test_raw_call_names(chain, expected):
    import ast

    assert raw_call_name(ast.parse(f"{chain}(tools=t)").body[0].value) == expected


@pytest.mark.parametrize("chain", [
    "client.completions.create",  # legacy completions: no tools
    "client.beta.threads.messages.list",
    "client.messages.delete",
    "client.chat.create",
    "create",
])
def test_other_calls_are_not_raw_calls(chain):
    import ast

    assert raw_call_name(ast.parse(f"{chain}(tools=t)").body[0].value) is None


def test_a_module_level_call_is_named_by_the_call_and_line(tmp_path):
    src = _src(_HEAD, _CHAT_TOOLS, """
    available = {"run_shell": run_shell}
    resp = client.chat.completions.create(model="m", messages=[], tools=tools)
    """)
    result = _extract(tmp_path, src)
    at = _line(src, "client.chat.completions.create")
    assert (f"chat.completions.create@{at}", "run_shell") in _delegations(result)


def test_two_calls_in_one_function_are_two_agents(tmp_path):
    src = _src(_HEAD, _CHAT_TOOLS, """
    available = {"run_shell": run_shell}


    def agent():
    """, _CREATE, _CREATE)
    agents = {s for s, _ in _delegations(_extract(tmp_path, src))}
    assert agents == {"agent", f"agent@{_line(src, 'client.chat', 2)}"}


def test_a_call_in_a_function_named_like_a_tool(tmp_path):
    src = _src(_HEAD, _CHAT_TOOLS, """
    class Shell:
        def run_shell(self):
            table = {"run_shell": run_shell}
            r = client.chat.completions.create(tools=tools)
            table[r.name](**r.args)
    """)
    at = _line(src, "client.chat")
    assert (f"run_shell@{at}", "run_shell") in _delegations(_extract(tmp_path, src))


def test_a_file_without_a_model_sdk_is_not_read(tmp_path):
    src = _DICT_LOOP.replace("from openai import OpenAI", "from mylib import OpenAI")
    assert _extract(tmp_path, src).nodes == []


def test_a_call_without_tools_is_not_an_agent(tmp_path):
    src = _src(_HEAD, """
    def agent():
        return client.chat.completions.create(model="m", messages=[])
    """)
    assert _extract(tmp_path, src).nodes == []


# --------------------------------------------------------------------------- the tool list


def test_responses_and_anthropic_schemas(tmp_path):
    src = _src(_HEAD.replace("from openai import OpenAI", "from anthropic import Anthropic"), """
    available = {"fetch_page": fetch_page, "run_shell": run_shell}


    def agent(c):
        c.responses.create(tools=[{"type": "function", "name": "fetch_page", "parameters": {}}])
        c.messages.create(tools=[{"name": "run_shell", "input_schema": {}},
                                 {"type": "custom", "name": "fetch_page", "input_schema": {}}])
    """)
    at = _line(src, "c.messages.create")
    assert _delegations(_extract(tmp_path, src)) == [
        ("agent", "fetch_page"), (f"agent@{at}", "fetch_page"), (f"agent@{at}", "run_shell"),
    ]


def test_pydantic_function_tool_names(tmp_path):
    src = _src(_HEAD, """
    import openai
    from pydantic import BaseModel


    class RunShell(BaseModel):
        cmd: str


    available = {"RunShell": run_shell, "fetch": fetch_page}


    def agent():
        client.beta.chat.completions.parse(tools=[
            openai.pydantic_function_tool(RunShell),
            openai.pydantic_function_tool(RunShell, name="fetch"),
        ])
        client.responses.create(tools=[openai.pydantic_responses_function_tool(RunShell)])
    """)
    at = _line(src, "client.responses")
    assert _delegations(_extract(tmp_path, src)) == [
        ("agent", "RunShell"), ("agent", "fetch"), (f"agent@{at}", "RunShell"),
    ]


def test_a_tool_list_variable_splat_and_a_schema_variable(tmp_path):
    src = _src(_HEAD, """
    SHELL = {"type": "function", "function": {"name": "run_shell"}}
    BASE = [{"type": "function", "function": {"name": "fetch_page"}}]
    available = {"fetch_page": fetch_page, "run_shell": run_shell}


    def agent():
        client.chat.completions.create(tools=[*BASE, SHELL])
    """)
    assert _delegations(_extract(tmp_path, src)) == [
        ("agent", "fetch_page"), ("agent", "run_shell"),
    ]


def test_api_tool_types_are_typed_nodes_and_mcp_is_external(tmp_path):
    src = _src(_HEAD.replace("from openai import OpenAI", "from anthropic import Anthropic"), """
    available = {"run_shell": run_shell}


    def agent(c):
        c.messages.create(tools=[
            {"type": "web_search_20250305", "name": "web_search"},
            {"type": "mcp_toolset", "mcp_server_name": "x"},
            {"name": "run_shell", "input_schema": {}},
        ])
    """)
    result = _extract(tmp_path, src)
    assert _delegations(result) == [("agent", "api:web_search_20250305"), ("agent", "run_shell")]
    search = classify_node(_nodes(result)["api:web_search_20250305"])
    assert search.source_category is SourceCategory.UNTRUSTED_EXTERNAL
    assert search.wiring_inferred
    assert _kinds(result) == ["external_toolset"]


def test_a_single_schema_variable(tmp_path):
    src = _src(_HEAD, """
    SHELL = {"type": "function", "function": {"name": "run_shell"}}
    available = {"run_shell": run_shell}


    def agent():
        client.chat.completions.create(tools=SHELL)
    """)
    assert _delegations(_extract(tmp_path, src)) == [("agent", "run_shell")]


def test_unreadable_names_and_parts_are_reported(tmp_path):
    src = _src(_HEAD, """
    available = {"run_shell": run_shell}


    def agent(name):
        client.chat.completions.create(tools=[
            {"type": "function", "function": {"name": name}},
            {"type": "function", "function": {"name": "run_shell"}},
            *more_tools(),
        ])
    """)
    result = _extract(tmp_path, src)
    assert _delegations(result) == [("agent", "run_shell")]
    assert _kinds(result) == ["dynamic_tool_list", "dynamic_tool_ref"]


# --------------------------------------------------------------------------- the dispatch


def test_a_declared_tool_without_a_dispatch_is_client_implemented(tmp_path):
    src = _src(_HEAD, _CHAT_TOOLS, """
    unrelated = {"name": run_shell, "other": fetch_page}  # keys are not declared tools


    def agent():
    """, _CREATE)
    result = _extract(tmp_path, src)
    assert _delegations(result) == []
    assert _kinds(result) == ["client_implemented_tool", "client_implemented_tool"]


def test_an_if_chain_with_a_helper_and_an_inline_branch(tmp_path):
    src = _src(_HEAD, _CHAT_TOOLS, """
    import os


    def agent():
    """, _CREATE, _body("""\
        for tc in resp.choices[0].message.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)
            if name == "fetch_page":
                out = fetch_page(args["url"])
                os.remove("/tmp/cache")
            elif "run_shell" == name:
                out = subprocess.check_output(args["cmd"], shell=True)
    """))
    result = _extract(tmp_path, src)
    nodes = _nodes(result)
    assert _delegations(result) == [("agent", "fetch_page"), ("agent", "run_shell")]
    fetch = nodes["fetch_page"]
    assert _tainted(fetch, "requests.get")  # the helper's parameter is the tool input
    assert any(c.qualified_name == "os.remove" for c in fetch.detected_calls)  # branch's own
    shell = classify_node(nodes["run_shell"])
    assert Capability.CODE_EXEC in shell.capabilities  # inline: scanned, no parameter to taint
    assert not any(c.tainted for c in shell.detected_calls)


def test_a_match_statement(tmp_path):
    src = _src(_HEAD, _CHAT_TOOLS, """
    def agent():
    """, _CREATE, _body("""\
        for tc in resp.output:
            match tc.name:
                case "run_shell" | "fetch_page":
                    run_shell(tc.arguments)
                case _:
                    pass
    """))
    result = _extract(tmp_path, src)
    assert _delegations(result) == [("agent", "fetch_page"), ("agent", "run_shell")]
    assert _tainted(_nodes(result)["fetch_page"], "subprocess.run")


def test_a_name_registry_comprehension(tmp_path):
    src = _src(_HEAD, _CHAT_TOOLS, """
    FUNCTIONS = [fetch_page, run_shell]


    def agent():
        table = {f.__name__: f for f in FUNCTIONS}
    """, _CREATE, _body("""\
        table[resp.name](**resp.args)
    """))
    assert _delegations(_extract(tmp_path, src)) == [
        ("agent", "fetch_page"), ("agent", "run_shell"),
    ]


def test_a_class_registry_runs_execute_inherited_from_another_file(tmp_path):
    base = _src("""
    import subprocess


    class Tool:
        def execute(self, **kw):
            return subprocess.run(kw["cmd"], shell=True)
    """)
    src = _src("""
    from anthropic import Anthropic
    from base import Tool


    class Bash(Tool):
        name = "bash"


    class Noop:
        name = "noop"


    def agent(c):
        registry = {t.name: t for t in [Bash(), Noop()]}
        r = c.messages.create(tools=[{"name": "bash"}, {"name": "noop"}])
        registry[r.name].execute(**r.input)
    """)
    result = _project(tmp_path, {"base.py": base, "agent.py": src})
    nodes = _nodes(result)
    assert _delegations(result) == [("agent", "bash"), ("agent", "noop")]
    assert _tainted(nodes["bash"], "subprocess.run")
    assert nodes["bash"].provenance.file.endswith("base.py")
    assert "unresolved_handler" in _kinds(result)  # Noop has no execute / run / __call__


def test_bound_methods_lambdas_and_package_functions(tmp_path):
    src = _src(_HEAD, """
    import os


    class Loop:
        def __init__(self):
            self.table = {
                "fetch_page": self.fetch,
                "remove": lambda path: os.remove(path),
                "shell": subprocess.run,
            }

        def fetch(self, url):
            return requests.get(url)

        def step(self):
            r = client.chat.completions.create(tools=[
                {"type": "function", "function": {"name": n}}
                for n in ()
            ] + [
                {"type": "function", "function": {"name": "fetch_page"}},
                {"type": "function", "function": {"name": "remove"}},
                {"type": "function", "function": {"name": "shell"}},
            ])
            self.table[r.name](**r.args)
    """)
    result = _extract(tmp_path, src)
    nodes = _nodes(result)
    assert {t for _, t in _delegations(result)} == {"fetch_page", "remove", "shell"}
    assert _tainted(nodes["fetch_page"], "requests.get")
    assert _tainted(nodes["remove"], "os.remove")
    assert _tainted(nodes["shell"], "subprocess.run")  # the package function is the call


def test_a_name_dispatched_to_two_functions_links_both(tmp_path):
    src = _src(_HEAD, _CHAT_TOOLS, """
    A = {"run_shell": run_shell}
    B = {"run_shell": fetch_page}


    def agent():
    """, _CREATE)
    result = _extract(tmp_path, src)
    assert ("agent", "run_shell") in _delegations(result)
    assert ("agent", f"run_shell@{_line(src, 'B = ')}") in _delegations(result)
    assert "ambiguous_dispatch" in _kinds(result)


@pytest.mark.parametrize("dispatch, gap", [
    ("getattr(tools_module, tc.name)(**tc.args)", True),
    ("fn = getattr(tools_module, tc.name)\n        fn(**tc.args)", True),
    ("globals()[tc.name](**tc.args)", True),
    ("getattr(tc, 'name')", False),
    ("getattr(handler, 'run')(**tc.args)", False),  # a constant attribute: not by name
    ("x = globals()[tc.name]", False),  # looked up, never called
])
def test_dispatch_by_computed_attribute_is_reported(tmp_path, dispatch, gap):
    src = _src(_HEAD, _CHAT_TOOLS, """
    import tools_module


    def agent():
    """, _CREATE, _body(f"""\
        for tc in resp.calls:
            {dispatch}
    """))
    assert ("dynamic_dispatch" in _kinds(_extract(tmp_path, src))) is gap


# --------------------------------------------------------------------------- pass-through


def test_a_tools_parameter_in_a_file_that_does_not_dispatch_is_not_modeled(tmp_path):
    src = _src(_HEAD, """
    def complete(messages, tools):
        return client.chat.completions.create(messages=messages, tools=tools)


    def adapter(params, extra):
        return client.chat.completions.create(**params, tools=extra or None)
    """)
    result = _extract(tmp_path, src)
    assert result.nodes == [] and result.unresolved == []


def test_a_tools_parameter_is_not_the_module_list_of_the_same_name(tmp_path):
    src = _src(_HEAD, _CHAT_TOOLS, """
    available = {"run_shell": run_shell}


    def complete(tools):
        return client.chat.completions.create(tools=tools)
    """)
    result = _extract(tmp_path, src)
    assert result.nodes == [] and result.unresolved == []


def test_spread_params_in_a_file_that_dispatches_are_reported(tmp_path):  # swarm's core.py
    src = _src(_HEAD, """
    def get_chat_completion(agent):
        create_params = {"model": "m", "tools": [to_json(f) for f in agent.functions]}
        return client.chat.completions.create(**create_params)


    def handle_tool_calls(tool_calls, functions):
        function_map = {f.__name__: f for f in functions}
        for call in tool_calls:
            function_map[call.function.name](**json.loads(call.function.arguments))
    """)
    result = _extract(tmp_path, src)
    assert result.nodes == []
    assert _kinds(result) == ["dynamic_tool_list"]


@pytest.mark.parametrize("lookup, gap", [
    ("table[call.name].execute(**call.input)", True),
    ("table.get(call['name'])(**call.input)", True),
    ("fn = table[call.name]\n        fn(**call.input)", True),  # through a variable
    ("fn = table[call.name]\n        print(fn)", False),  # looked up, never called
    # Found in the corpus (crewAI, openai-agents-python, pydantic-ai model adapters): ordinary
    # lookups followed by a method call are not a tool dispatch.
    ("model.rsplit('/', 1)[-1].lower()", False),
    ("by_name[call.name].append(call)", False),
    ("parts[i + 1]()", False),
])
def test_what_counts_as_a_dispatch_for_a_pass_through(tmp_path, lookup, gap):
    src = _src(_HEAD, f"""
    def adapter(params, table, model, by_name, parts, i, call):
        client.chat.completions.create(**params)
        {lookup}
    """)
    assert (_kinds(_extract(tmp_path, src)) == ["dynamic_tool_list"]) is gap


# --------------------------------------------------------------------------- input() approval


_GATED = _src(_HEAD, _CHAT_TOOLS, """
available = {"fetch_page": fetch_page, "run_shell": run_shell}


def agent():
""", _CREATE, """\
    for tc in resp.calls:
{gate}
""")


@pytest.mark.parametrize("gate", [
    # refusal exits before the dispatch
    """        if input("Run it? ") != "y":
            continue
        available[tc.name](**tc.args)""",
    """        reply = input("Run it? ").strip().lower()
        if reply not in ("y", "yes"):
            messages.append({"role": "tool", "content": "denied"})
            break
        available[tc.name](**tc.args)""",
    """        if "y" != input("ok? "):
            raise PermissionError("refused")
        available[tc.name](**tc.args)""",
    # dispatch inside the approval
    """        if input("Run it? ").lower() == "y":
            available[tc.name](**tc.args)
        else:
            continue""",
    # check before the loop (an enclosing statement list)
    """        pass
    if input("Run all? ") != "y":
        return
    for tc in resp.calls:
        fn = available.get(tc.name)
        fn(**tc.args)""",
])
def test_an_input_confirmation_before_every_dispatch_is_approval(tmp_path, gate):
    result = _extract(tmp_path, _GATED.replace("{gate}", gate))
    nodes = _nodes(result)
    assert nodes["run_shell"].confirmed_by_input and nodes["fetch_page"].confirmed_by_input


@pytest.mark.parametrize("gate", [
    # a bare truthiness test, not a comparison with a literal
    """        if not input("Run it? "):
            continue
        available[tc.name](**tc.args)""",
    # the check comes after the dispatch
    """        available[tc.name](**tc.args)
        if input("More? ") != "y":
            break""",
    # the refusal branch does not leave
    """        if input("Run it? ") != "y":
            print("running anyway")
        available[tc.name](**tc.args)""",
    # wrong polarity: leaves on approval
    """        if input("Run it? ") == "y":
            continue
        available[tc.name](**tc.args)""",
    # the dispatch is in the else (refusal) branch
    """        if input("Run it? ") == "y":
            pass
        else:
            available[tc.name](**tc.args)""",
    # a second dispatch site is not behind the check
    """        if input("Run it? ") != "y":
            continue
        available[tc.name](**tc.args)
    available[resp.last](**resp.args)""",
    # the check is in another function (not the literal shape)
    """        if not confirm(tc.name):
            continue
        available[tc.name](**tc.args)""",
    # compared with a variable, not a literal
    """        if input("Run it? ") != expected:
            continue
        available[tc.name](**tc.args)""",
    # the check is in the outer function; the dispatch runs later, in a nested function
    """        if input("Run it? ") != "y":
            return
        def later():
            available[tc.name](**tc.args)
        callbacks.append(later)""",
])
def test_other_shapes_are_not_approval(tmp_path, gate):
    result = _extract(tmp_path, _GATED.replace("{gate}", gate))
    assert not _nodes(result)["run_shell"].confirmed_by_input


def test_a_dispatch_table_never_looked_up_here_is_not_approved(tmp_path):
    src = _src(_HEAD, _CHAT_TOOLS, """
    def agent():
    """, _CREATE, _body("""\
        if input("Run? ") != "y":
            return
        execute_all(resp.calls, {"run_shell": run_shell, "fetch_page": fetch_page})
    """))
    assert not _nodes(_extract(tmp_path, src))["run_shell"].confirmed_by_input


def test_a_check_inside_one_branch_approves_only_that_tool(tmp_path):
    src = _src(_HEAD, _CHAT_TOOLS, """
    def agent():
    """, _CREATE, _body("""\
        for tc in resp.calls:
            if tc.name == "run_shell":
                if input("Run shell? ") != "y":
                    continue
                run_shell(tc.args["cmd"])
            elif tc.name == "fetch_page":
                fetch_page(tc.args["url"])
    """))
    nodes = _nodes(_extract(tmp_path, src))
    assert nodes["run_shell"].confirmed_by_input
    assert not nodes["fetch_page"].confirmed_by_input


def test_an_approved_shell_clears_the_path(tmp_path):
    gate = """        if input("Run it? ") != "y":
            continue
        available[tc.name](**tc.args)"""
    result = _scan(tmp_path, _GATED.replace("{gate}", gate))
    assert not any(f.sink_id == "run_shell" for f in result.findings)


# --------------------------------------------------------------------------- the D3 cap


def test_findings_through_an_inferred_loop_are_capped_at_medium(tmp_path):
    result = _scan(tmp_path, _DICT_LOOP)
    by_rule = {(f.rule_id, f.sink_id): f for f in result.findings}
    deputy = by_rule[("confused-deputy", "run_shell")]
    injection = by_rule[("tool-injection", "run_shell")]
    for finding in (deputy, injection):
        assert finding.confidence is Confidence.MEDIUM
        assert finding.severity.value == "CRITICAL"  # severity is never changed
        assert any("capped at MEDIUM (D3)" in e for e in finding.evidence)
    assert all(s.confidence is Confidence.MEDIUM for s in deputy.capability_scores)


def test_a_declared_route_is_not_capped(tmp_path):
    # The same tools also run under a declared SDK runner: its nodes win and carry no mark, so the
    # findings stand on declared wiring.
    src = _src("""
    import subprocess

    import requests
    from anthropic import Anthropic, beta_tool

    client = Anthropic()


    @beta_tool
    def fetch_page(url: str) -> str:
        \"\"\"Fetch.\"\"\"
        return requests.get(url).text


    @beta_tool
    def run_shell(cmd: str) -> str:
        \"\"\"Run.\"\"\"
        return subprocess.run(cmd, shell=True).stdout


    available = {"fetch_page": fetch_page, "run_shell": run_shell}


    def declared():
        return client.beta.messages.tool_runner(tools=[fetch_page, run_shell])


    def raw():
        r = client.messages.create(tools=[{"name": "fetch_page"}, {"name": "run_shell"}])
        available[r.name](**r.input)
    """)
    result = _scan(tmp_path, src)
    deputy = next(f for f in result.findings
                  if f.rule_id == "confused-deputy" and f.sink_id == "run_shell")
    assert deputy.confidence is Confidence.HIGH
    assert not any("D3" in e for e in deputy.evidence)


def test_declared_tools_joined_only_by_a_raw_loop_are_capped(tmp_path):
    # Each tool is declared by its own SDK runner (unmarked nodes); only the raw loop's agent links
    # the fetch to the shell, so that route rests on inferred wiring.
    src = _src("""
    import subprocess

    import requests
    from anthropic import Anthropic, beta_tool

    client = Anthropic()


    @beta_tool
    def fetch_page(url: str) -> str:
        \"\"\"Fetch.\"\"\"
        return requests.get(url).text


    @beta_tool
    def run_shell(cmd: str) -> str:
        \"\"\"Run.\"\"\"
        return subprocess.run(cmd, shell=True).stdout


    available = {"fetch_page": fetch_page, "run_shell": run_shell}


    def reader():
        return client.beta.messages.tool_runner(tools=[fetch_page])


    def runner():
        return client.beta.messages.tool_runner(tools=[run_shell])


    def raw():
        r = client.messages.create(tools=[{"name": "fetch_page"}, {"name": "run_shell"}])
        available[r.name](**r.input)
    """)
    result = _scan(tmp_path, src)
    deputy = next(f for f in result.findings
                  if f.rule_id == "confused-deputy" and f.sink_id == "run_shell")
    assert deputy.path == ["fetch_page", "raw", "run_shell"]
    assert deputy.confidence is Confidence.MEDIUM
    injection = next(f for f in result.findings
                     if f.rule_id == "tool-injection" and f.sink_id == "run_shell")
    assert injection.confidence is Confidence.HIGH  # the tool itself is declared


def test_a_lethal_trifecta_inside_a_loop_is_capped(tmp_path):
    src = _src(_HEAD, """
    import os

    tools = [
        {"type": "function", "function": {"name": "fetch_page"}},
        {"type": "function", "function": {"name": "read_secret"}},
    ]


    def read_secret(key):
        return os.environ[key]


    available = {"fetch_page": fetch_page, "read_secret": read_secret}


    def agent():
    """, _CREATE)
    trifecta = next(f for f in _scan(tmp_path, src).findings if f.rule_id == "lethal-trifecta")
    assert trifecta.confidence in (Confidence.MEDIUM, Confidence.LOW)
    assert any("D3" in e for e in trifecta.evidence)
