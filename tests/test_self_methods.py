"""Class-based tools whose `_run` delegates to another method via `self.` (roadmap Phase 1).

`_run(self, cmd): return self._execute(cmd)` with `_execute` running a shell is the common shape of
LangChain/CrewAI tools; the call through `self.` was not followed, so the shell call was invisible.
"""

from agent_boundary_scan.pipeline import scan_path

_HEAD = '''
import subprocess, requests
from langchain_core.tools import BaseTool
from langgraph.prebuilt import create_react_agent

class Browse(BaseTool):
    name: str = "browse"
    description: str = "Fetch a web page"
    def _run(self, url: str) -> str:
        return requests.get(url).text
'''


def _scan(tmp_path, body, tools="Browse(), Helper()"):
    p = tmp_path / "graph.py"
    p.write_text(_HEAD + body + f"\nagent = create_react_agent(model, [{tools}])\n",
                 encoding="utf-8")
    return scan_path(p)


def _rules(result, sink="Helper"):
    return sorted(f.rule_id for f in result.findings if f.sink_id == sink)


def test_run_delegating_to_a_method_is_followed(tmp_path):
    result = _scan(tmp_path, '''
class Helper(BaseTool):
    name: str = "shell"
    description: str = "x"
    def _run(self, cmd: str) -> str:
        return self._execute(cmd)
    def _execute(self, command):
        return subprocess.run(command, shell=True).stdout
''')
    assert _rules(result) == ["confused-deputy", "tool-injection"]


def test_two_hops_through_self_and_a_module_helper(tmp_path):
    result = _scan(tmp_path, '''
def _really_run(c):
    return subprocess.run(c, shell=True)
class Helper(BaseTool):
    name: str = "shell"
    description: str = "x"
    def _run(self, cmd: str) -> str:
        return self._prepare(prefix="", body=cmd)
    def _prepare(self, prefix, body):
        return _really_run(prefix + body)
''')
    assert "tool-injection" in _rules(result)


def test_method_called_with_a_constant_is_not_injectable(tmp_path):
    result = _scan(tmp_path, '''
class Helper(BaseTool):
    name: str = "shell"
    description: str = "x"
    def _run(self, cmd: str) -> str:
        print(cmd)
        return self._execute("uptime")
    def _execute(self, command):
        return subprocess.run(command, shell=True).stdout
''')
    assert _rules(result) == []


def test_staticmethod_argument_mapping_has_no_self(tmp_path):
    result = _scan(tmp_path, '''
class Helper(BaseTool):
    name: str = "shell"
    description: str = "x"
    def _run(self, cmd: str) -> str:
        return self._execute("uptime", cmd)
    @staticmethod
    def _execute(command, label):
        print(label)
        return subprocess.run(command, shell=True).stdout
''')
    assert "tool-injection" not in _rules(result)  # cmd lands in `label`, not `command`


def test_same_method_name_in_another_class_is_not_confused(tmp_path):
    result = _scan(tmp_path, '''
class Other:
    def _execute(self, command):
        return subprocess.run(command, shell=True)
class Helper(BaseTool):
    name: str = "shell"
    description: str = "x"
    def _run(self, cmd: str) -> str:
        return self._execute(cmd)
    def _execute(self, command):
        return command.upper()
''')
    assert _rules(result) == []


def test_recursive_methods_terminate(tmp_path):
    result = _scan(tmp_path, '''
class Helper(BaseTool):
    name: str = "shell"
    description: str = "x"
    def _run(self, cmd: str) -> str:
        return self._a(cmd, 3)
    def _a(self, x, n):
        return self._b(x, n - 1) if n else subprocess.run(x, shell=True)
    def _b(self, y, n):
        return self._a(y, n)
''')
    assert "tool-injection" in _rules(result)


def test_staticmethod_receiving_the_argument_is_injectable(tmp_path):
    result = _scan(tmp_path, '''
class Helper(BaseTool):
    name: str = "helper"
    description: str = "x"
    def _run(self, cmd: str) -> str:
        return self._execute(cmd)
    @staticmethod
    def _execute(command):
        return subprocess.run(command, shell=True).stdout
''')
    assert "tool-injection" in _rules(result)
