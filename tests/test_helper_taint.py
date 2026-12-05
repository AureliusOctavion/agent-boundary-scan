"""Taint follows a tool's input into local helper functions (review: found while fixing bug 1).

`def run_command(cmd): return _exec(cmd)` with `_exec` running a shell used to produce no
command-injection finding at all: helpers were scanned for capabilities but not for taint, so the
shell call looked hardcoded and the tool was even dropped as "not exploitable". Expectations here
come from the data flow in each snippet, not from the implementation.
"""

from agent_boundary_scan.pipeline import scan_path

_HEAD = "import subprocess, requests\nfrom langgraph.prebuilt import create_react_agent\n"
_FETCH = "def fetch(url):\n    return requests.get(url).text\n"


def _scan(tmp_path, body):
    p = tmp_path / "graph.py"
    p.write_text(_HEAD + _FETCH + body, encoding="utf-8")
    return scan_path(p)


def _rules_for(result, sink):
    return sorted(f.rule_id for f in result.findings if f.sink_id == sink)


def test_argument_passed_to_a_shell_helper_is_injectable(tmp_path):
    result = _scan(tmp_path, '''
def _exec(command):
    return subprocess.run(command, shell=True).stdout
def run_command(cmd):
    return _exec(cmd)
agent = create_react_agent(model, [fetch, run_command])
''')
    assert _rules_for(result, "run_command") == ["confused-deputy", "tool-injection"]
    inj = next(f for f in result.findings if f.rule_id == "tool-injection"
               and f.sink_id == "run_command")
    assert inj.cwe == "CWE-78"


def test_taint_follows_two_helpers_and_keyword_arguments(tmp_path):
    result = _scan(tmp_path, '''
def _inner(*, line):
    return subprocess.run(line, shell=True)
def _outer(prefix, payload):
    full = prefix + payload
    return _inner(line=full)
def run_command(cmd):
    return _outer("echo ", payload=cmd)
agent = create_react_agent(model, [fetch, run_command])
''')
    assert "tool-injection" in _rules_for(result, "run_command")


def test_helper_called_with_a_constant_stays_hardcoded(tmp_path):
    result = _scan(tmp_path, '''
def _exec(command):
    return subprocess.run(command, shell=True).stdout
def uptime(verbose):
    return _exec("uptime")
agent = create_react_agent(model, [fetch, uptime])
''')
    assert _rules_for(result, "uptime") == []  # fixed command: not injectable, not a sink


def test_taint_goes_only_to_the_parameter_that_receives_it(tmp_path):
    result = _scan(tmp_path, '''
def _exec(command, label):
    print(label)
    return subprocess.run(command, shell=True).stdout
def run(note):
    return _exec("uptime", note)
agent = create_react_agent(model, [fetch, run])
''')
    assert "tool-injection" not in _rules_for(result, "run")


def test_sanitized_argument_does_not_taint_the_helper(tmp_path):
    result = _scan(tmp_path, '''
import shlex
def _exec(command):
    return subprocess.run(command, shell=True).stdout
def run(cmd):
    return _exec(shlex.quote(cmd))
agent = create_react_agent(model, [fetch, run])
''')
    assert "tool-injection" not in _rules_for(result, "run")


def test_recursive_and_mutually_recursive_helpers_terminate(tmp_path):
    result = _scan(tmp_path, '''
def _a(x, n):
    if n:
        return _b(x, n - 1)
    return subprocess.run(x, shell=True)
def _b(y, n):
    return _a(y, n)
def run(cmd):
    return _a(cmd, 3)
agent = create_react_agent(model, [fetch, run])
''')
    assert "tool-injection" in _rules_for(result, "run")


def test_starred_arguments_taint_every_parameter(tmp_path):
    result = _scan(tmp_path, '''
def _exec(a, b):
    return subprocess.run(b, shell=True)
def run(*parts):
    return _exec(*parts)
agent = create_react_agent(model, [fetch, run])
''')
    assert "tool-injection" in _rules_for(result, "run")


def test_constant_keyword_argument_does_not_taint_its_parameter(tmp_path):
    result = _scan(tmp_path, '''
def _exec(label, command="true"):
    print(label)
    return subprocess.run(command, shell=True).stdout
def run(note):
    return _exec(note, command="uptime")
agent = create_react_agent(model, [fetch, run])
''')
    assert "tool-injection" not in _rules_for(result, "run")
