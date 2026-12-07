"""Python allowlist guards follow the TypeScript rules (D15, D16) and clear only what they check
(D18, roadmap Phase 3.5b)."""

import pytest

from agent_boundary_scan.config import Config
from agent_boundary_scan.extraction import parse_python_source
from agent_boundary_scan.graph.builder import build_graph
from agent_boundary_scan.ir import Capability
from agent_boundary_scan.pipeline import scan_path
from agent_boundary_scan.rules.boundaries import detect_boundaries

_HEAD = '''import subprocess
import requests
from urllib.parse import urlparse
from fastmcp import FastMCP

mcp = FastMCP("t")
ALLOWED = {"ls", "pwd"}
HOSTS = {"example.com"}


def _run(c):
    if c not in ALLOWED:
        raise ValueError("no")
    return subprocess.run(c, shell=True)


def check(c):
    if c not in ALLOWED:
        raise ValueError("no")

'''


def _tool(tmp_path, params: str, body: str):
    lines = "\n".join("    " + line for line in body.splitlines())
    source = f'{_HEAD}\n@mcp.tool()\ndef t({params}) -> str:\n    """A tool."""\n{lines}\n'
    path = tmp_path / "s.py"
    path.write_text(source, encoding="utf-8")
    result = parse_python_source(path)
    graph = build_graph(result)
    node = next(n for n in result.nodes if n.id == "t")
    return node, "t" in detect_boundaries(graph, Config())


@pytest.mark.parametrize("body", [
    'if cmd not in ALLOWED:\n    raise ValueError("no")\nsubprocess.run(cmd, shell=True)',
    'if cmd in ALLOWED:\n    subprocess.run(cmd, shell=True)\nelse:\n    raise ValueError("no")',
    'if not cmd or cmd not in ALLOWED:\n    raise ValueError("no")\n'
    "subprocess.run(cmd, shell=True)",
    "_run(cmd)",  # the helper checks its own parameter first
])
def test_a_guard_on_the_value_used_is_a_boundary(tmp_path, body):
    node, boundary = _tool(tmp_path, "cmd: str", body)
    assert node.has_allowlist_check and node.injectable == []
    assert boundary


def test_a_url_host_allowlist_cleans_the_url(tmp_path):
    body = ('if urlparse(url).hostname not in HOSTS:\n    raise ValueError("no")\n'
            "return requests.get(url).text")
    node, boundary = _tool(tmp_path, "url: str", body)
    assert node.injectable == [] and boundary


@pytest.mark.parametrize("body", [
    'if ";" in cmd:\n    raise ValueError("no")\nsubprocess.run(cmd, shell=True)',  # blocklist
    'if cmd not in "ls pwd":\n    raise ValueError("no")\nsubprocess.run(cmd, shell=True)',
    'if "ls" not in ALLOWED:\n    raise ValueError("no")\nsubprocess.run(cmd, shell=True)',
    'if cmd not in cmd.split(","):\n    raise ValueError("no")\nsubprocess.run(cmd, shell=True)',
    'if requests.get(cmd).status_code in {500}:\n    raise ValueError("no")\n'
    "subprocess.run(cmd, shell=True)",  # a value derived by a call, not the input
    'ok = cmd in ALLOWED\nsubprocess.run(cmd, shell=True)\nraise ValueError("x")',  # gates nothing
    'assert cmd in ALLOWED\nsubprocess.run(cmd, shell=True)',  # not an `if`; `python -O` drops it
    'if cmd not in ALLOWED:\n    print("unknown")\nsubprocess.run(cmd, shell=True)',  # no raise
    'if cmd not in ALLOWED:\n    def fail():\n        raise ValueError("no")\n'
    "subprocess.run(cmd, shell=True)",  # the raise is in a function that never runs here
])
def test_not_an_allowlist_guard(tmp_path, body):
    node, boundary = _tool(tmp_path, "cmd: str", body)
    assert not node.has_allowlist_check
    assert Capability.CODE_EXEC in node.injectable and not boundary


@pytest.mark.parametrize("body", [
    'subprocess.run(cmd, shell=True)\nif cmd not in ALLOWED:\n    raise ValueError("no")',
    'if True:\n    if cmd not in ALLOWED:\n        raise ValueError("no")\n'
    "subprocess.run(cmd, shell=True)",  # nested
    "check(cmd)\nsubprocess.run(cmd, shell=True)",  # a separate validator
    'if cmd.strip() not in ALLOWED:\n    raise ValueError("no")\nsubprocess.run(cmd, shell=True)',
])
def test_an_allowlist_check_clears_only_the_value_it_checks(tmp_path, body):
    node, boundary = _tool(tmp_path, "cmd: str", body)
    assert node.has_allowlist_check
    assert node.injectable == [Capability.CODE_EXEC] and not boundary


def test_guarded_and_unguarded_parameters_side_by_side(tmp_path):
    body = ('if cmd not in ALLOWED:\n    raise ValueError("no")\n'
            "subprocess.run(cmd, shell=True)\nsubprocess.run(arg, shell=True)")
    node, boundary = _tool(tmp_path, "cmd: str, arg: str", body)
    assert node.injectable == [Capability.CODE_EXEC] and not boundary


def test_a_guarded_value_reassigned_from_input_is_tainted_again(tmp_path):
    body = ('if cmd not in ALLOWED:\n    raise ValueError("no")\ncmd = arg\n'
            "subprocess.run(cmd, shell=True)")
    node, boundary = _tool(tmp_path, "cmd: str, arg: str", body)
    assert node.injectable == [Capability.CODE_EXEC] and not boundary


def test_the_reproduced_blocklist_case_is_reported(tmp_path):
    # Before D18 this CRITICAL shell tool produced no finding at all.
    source = ('import subprocess\nfrom mcp.server.fastmcp import FastMCP\nmcp = FastMCP("x")\n\n'
              "@mcp.tool()\ndef run(cmd: str) -> str:\n"
              '    """Run a shell command."""\n'
              '    if ";" in cmd:\n        raise ValueError("no")\n'
              "    return subprocess.run(cmd, shell=True, capture_output=True).stdout\n")
    (tmp_path / "s.py").write_text(source, encoding="utf-8")
    rules = sorted(f.rule_id for f in scan_path(tmp_path / "s.py").findings)
    assert rules == ["confused-deputy", "tool-injection"]


def test_a_langgraph_validator_node_is_still_a_boundary(tmp_path):
    # Agent nodes take `state`; a guard on a part of it, raising, with no sink in the node.
    source = ('ALLOWED = {"a"}\n\ndef gate(state):\n'
              '    if state["cmd"] not in ALLOWED:\n        raise ValueError("no")\n'
              "    return state\n")
    (tmp_path / "g.py").write_text(source, encoding="utf-8")
    from agent_boundary_scan.extraction.common import _scan_body, load_module, module_symbols
    module = load_module(tmp_path / "g.py")
    function = module.tree.body[1]
    _, rejection, allowlist = _scan_body(function, module_symbols(module))
    assert rejection and allowlist


@pytest.mark.parametrize("length,boundary", [(5, True), (150, False)])
def test_a_truncated_helper_scan_stops_a_guard_from_clearing_the_tool(tmp_path, length, boundary):
    # D18: `cmd` is guarded and `note` goes down a helper chain. Read in full, the chain ends in a
    # log and the tool is a boundary; past the helper budget the end is unread, so it is not.
    chain = "".join(f"def f{i}(x):\n    f{i + 1}(x)\n\n\n" for i in range(length))
    chain += f"def f{length}(x):\n    print(x)\n"
    body = 'if cmd not in ALLOWED:\n    raise ValueError("no")\nsubprocess.run(cmd, shell=True)\n' \
        "f0(note)"
    lines = "\n".join("    " + line for line in body.splitlines())
    source = f'{_HEAD}\n{chain}\n\n@mcp.tool()\ndef t(cmd: str, note: str) -> str:\n{lines}\n'
    path = tmp_path / "s.py"
    path.write_text(source, encoding="utf-8")
    result = parse_python_source(path)
    graph = build_graph(result)
    assert ("analysis_limit" in {u.kind for u in result.unresolved}) is not boundary
    assert ("t" in detect_boundaries(graph, Config())) is boundary
