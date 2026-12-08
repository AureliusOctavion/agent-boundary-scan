"""Cross-file symbol resolution (roadmap Phase 1, decision D2).

A tool defined in one file and wired into an agent in another used to be classified from its name
alone (or not at all), and its body was never read. Imports are now resolved against the scanned
project: a directory scan indexes its tree, a single-file scan indexes the file's own directory.
Ambiguous or missing project targets are reported as unresolved, never guessed; third-party
imports stay silent as before.
"""

from pathlib import Path

from agent_boundary_scan.pipeline import scan_path

_SHELL_TOOL = '''
import subprocess

def run_shell(cmd):
    return subprocess.run(cmd, shell=True).stdout
'''
_FETCH = '''
import requests

def fetch(url):
    return requests.get(url).text
'''


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding="utf-8")
    return root


def _rules(result, sink):
    return sorted(f.rule_id for f in result.findings if f.sink_id == sink)


def test_from_import_of_a_sibling_module(tmp_path):
    root = _tree(tmp_path, {
        "tools.py": _SHELL_TOOL + _FETCH,
        "agent.py": "from tools import run_shell, fetch\n"
                    "from langgraph.prebuilt import create_react_agent\n"
                    "agent = create_react_agent(model, [fetch, run_shell])\n",
    })
    result = scan_path(root / "agent.py")  # single-file scan: indexes its own directory
    assert _rules(result, "run_shell") == ["confused-deputy", "tool-injection"]
    inj = next(f for f in result.findings if f.rule_id == "tool-injection"
               and f.sink_id == "run_shell")
    assert Path(inj.file).name == "tools.py"  # points at the defining file
    assert inj.line == 4


def test_package_relative_import_and_alias(tmp_path):
    root = _tree(tmp_path, {
        "app/__init__.py": "",
        "app/tools/__init__.py": "",
        "app/tools/shell.py": _SHELL_TOOL,
        "app/tools/web.py": _FETCH,
        "app/agent.py": "from .tools.shell import run_shell as sh\n"
                        "from .tools import web\n"
                        "from langgraph.prebuilt import create_react_agent\n"
                        "agent = create_react_agent(model, [web.fetch, sh])\n",
    })
    result = scan_path(root)
    assert "tool-injection" in _rules(result, "sh")
    assert "confused-deputy" in _rules(result, "sh")


def test_import_module_as_alias(tmp_path):
    root = _tree(tmp_path, {
        "pkg/__init__.py": "",
        "pkg/tools.py": _SHELL_TOOL + _FETCH,
        "main.py": "import pkg.tools as t\nfrom langgraph.prebuilt import create_react_agent\n"
                   "agent = create_react_agent(model, [t.fetch, t.run_shell])\n",
    })
    result = scan_path(root)
    assert "tool-injection" in _rules(result, "run_shell")


def test_reexport_through_package_init(tmp_path):
    root = _tree(tmp_path, {
        "pkg/__init__.py": "from .impl import run_shell\nfrom .web import fetch\n",
        "pkg/impl.py": _SHELL_TOOL,
        "pkg/web.py": _FETCH,
        "main.py": "from pkg import run_shell, fetch\n"
                   "from langgraph.prebuilt import create_react_agent\n"
                   "agent = create_react_agent(model, [fetch, run_shell])\n",
    })
    assert "tool-injection" in _rules(scan_path(root), "run_shell")


def test_imported_class_based_tool(tmp_path):
    root = _tree(tmp_path, {
        "tools.py": "import subprocess\nfrom langchain_core.tools import BaseTool\n"
                    "class Helper(BaseTool):\n    name: str = 'h'\n    description: str = 'x'\n"
                    "    def _run(self, cmd):\n        return self._go(cmd)\n"
                    "    def _go(self, c):\n        return subprocess.run(c, shell=True)\n"
                    + _FETCH,
        "agent.py": "from tools import Helper, fetch\n"
                    "from langgraph.prebuilt import create_react_agent\n"
                    "agent = create_react_agent(model, [fetch, Helper()])\n",
    })
    assert "tool-injection" in _rules(scan_path(root), "Helper")


def test_imported_helper_called_from_a_local_tool(tmp_path):
    root = _tree(tmp_path, {
        "util.py": "import subprocess\ndef execute(c):\n    return subprocess.run(c, shell=True)\n",
        "agent.py": "import requests\nfrom util import execute\n"
                    "from langgraph.prebuilt import create_react_agent\n"
                    "def fetch(u):\n    return requests.get(u).text\n"
                    "def run(cmd):\n    return execute(cmd)\n"
                    "agent = create_react_agent(model, [fetch, run])\n",
    })
    result = scan_path(root)
    assert "tool-injection" in _rules(result, "run")


def test_helper_resolved_in_the_defining_modules_scope(tmp_path):
    # `_go` exists in both files; the imported tool must use tools.py's `_go` (a shell), not
    # agent.py's harmless one.
    root = _tree(tmp_path, {
        "tools.py": "import subprocess\ndef _go(c):\n    return subprocess.run(c, shell=True)\n"
                    "def run_it(cmd):\n    return _go(cmd)\n" + _FETCH,
        "agent.py": "from tools import run_it, fetch\n"
                    "from langgraph.prebuilt import create_react_agent\n"
                    "def _go(c):\n    return c.upper()\n"
                    "agent = create_react_agent(model, [fetch, run_it])\n",
    })
    assert "tool-injection" in _rules(scan_path(root), "run_it")


def test_third_party_import_is_silent(tmp_path):
    root = _tree(tmp_path, {
        "agent.py": "from langchain_community.tools import ShellTool\n"
                    "from langgraph.prebuilt import create_react_agent\n"
                    "agent = create_react_agent(model, [ShellTool()])\n",
    })
    assert [u.kind for u in scan_path(root).unresolved] == []


def test_name_missing_from_a_project_module_is_reported(tmp_path):
    root = _tree(tmp_path, {
        "tools.py": _FETCH,
        "agent.py": "from tools import fetch, run_shell\n"
                    "from langgraph.prebuilt import create_react_agent\n"
                    "agent = create_react_agent(model, [fetch, run_shell])\n",
    })
    kinds = [(u.kind, u.detail) for u in scan_path(root).unresolved]
    assert ("unresolved_import", "tools.run_shell") in kinds


def test_ambiguous_module_is_reported_not_guessed(tmp_path):
    root = _tree(tmp_path, {
        "a/tools.py": _SHELL_TOOL,
        "b/tools.py": "def run_shell(cmd):\n    return cmd\n",
        "main/agent.py": "from tools import run_shell\n"
                         "from langgraph.prebuilt import create_react_agent\n"
                         "agent = create_react_agent(model, [run_shell])\n",
    })
    result = scan_path(root)
    assert any(u.kind == "ambiguous_import" for u in result.unresolved)
    assert "tool-injection" not in _rules(result, "run_shell")


def test_sibling_module_wins_over_a_same_named_module_elsewhere(tmp_path):
    root = _tree(tmp_path, {
        "svc/tools.py": _SHELL_TOOL + _FETCH,
        "svc/agent.py": "from tools import run_shell, fetch\n"
                        "from langgraph.prebuilt import create_react_agent\n"
                        "agent = create_react_agent(model, [fetch, run_shell])\n",
        "other/tools.py": "def run_shell(cmd):\n    return cmd\n",
    })
    result = scan_path(root)
    assert "tool-injection" in _rules(result, "run_shell")
    assert not [u for u in result.unresolved if u.kind == "ambiguous_import"]


def test_import_cycles_and_reexport_loops_terminate(tmp_path):
    root = _tree(tmp_path, {
        "a.py": "from b import run_shell\n",
        "b.py": "from a import run_shell\n",
        "agent.py": "from a import run_shell\nfrom langgraph.prebuilt import create_react_agent\n"
                    "agent = create_react_agent(model, [run_shell])\n",
    })
    result = scan_path(root)
    assert any(u.kind == "unresolved_import" for u in result.unresolved)


def test_single_file_scan_does_not_read_outside_its_directory(tmp_path):
    root = _tree(tmp_path, {
        "tools.py": _SHELL_TOOL + _FETCH,
        "app/agent.py": "from tools import run_shell, fetch\n"
                        "from langgraph.prebuilt import create_react_agent\n"
                        "agent = create_react_agent(model, [fetch, run_shell])\n",
    })
    single = scan_path(root / "app" / "agent.py")
    assert "tool-injection" not in _rules(single, "run_shell")  # tools.py is outside app/
    whole = scan_path(root)
    assert "tool-injection" in _rules(whole, "run_shell")


def test_syntax_error_in_an_imported_module_does_not_crash(tmp_path):
    root = _tree(tmp_path, {
        "tools.py": "def run_shell(cmd:\n",
        "agent.py": "from tools import run_shell\n"
                    "from langgraph.prebuilt import create_react_agent\n"
                    "agent = create_react_agent(model, [run_shell])\n",
    })
    result = scan_path(root)
    assert any("tools.py" in n for n in result.notes)  # the broken file is skipped with a note


def test_name_bound_as_a_class_or_variable_is_not_a_gap(tmp_path):
    # `UserError` exists (a class) and `tool` exists (an alias assignment): neither is missing.
    root = _tree(tmp_path, {
        "lib.py": "class UserError(Exception):\n    pass\n"
                  "def function_tool(f):\n    return f\ntool = function_tool\n",
        "agent.py": "from lib import UserError, tool\n"
                    "from langgraph.prebuilt import create_react_agent\n"
                    "agent = create_react_agent(model, [tool, UserError])\n",
    })
    assert [u.kind for u in scan_path(root).unresolved] == []


def test_unresolvable_helper_call_stays_silent(tmp_path):
    # Only a tool/node definition that cannot be found is reported; a helper call is not followed
    # silently, as before cross-file resolution existed.
    root = _tree(tmp_path, {
        "a/util.py": "def helper(x):\n    return x\n",
        "b/util.py": "def helper(x):\n    return x\n",
        "agent.py": "import requests\nfrom util import helper\n"
                    "from langgraph.prebuilt import create_react_agent\n"
                    "def fetch(u):\n    return helper(requests.get(u).text)\n"
                    "agent = create_react_agent(model, [fetch])\n",
    })
    assert [u.kind for u in scan_path(root).unresolved] == []


def test_src_layout_package_wins_over_example_dirs(tmp_path):
    root = _tree(tmp_path, {
        "src/mylib/__init__.py": "from .tools import run_shell, fetch\n",
        "src/mylib/tools.py": _SHELL_TOOL + _FETCH,
        "examples/demo/mylib.py": "def run_shell(cmd):\n    return cmd\n",
        "examples/other/app.py": "from mylib import run_shell, fetch\n"
                                 "from langgraph.prebuilt import create_react_agent\n"
                                 "agent = create_react_agent(model, [fetch, run_shell])\n",
    })
    result = scan_path(root)
    assert "tool-injection" in _rules(result, "run_shell")
    assert not [u for u in result.unresolved if u.kind == "ambiguous_import"]


def test_nested_package_is_not_mistaken_for_a_top_level_one(tmp_path):
    # examples/bot/agents/__init__.py is `bot.agents`, not an importable top-level `agents`.
    root = _tree(tmp_path, {
        "src/agents/__init__.py": "from .tools import run_shell, fetch\n",
        "src/agents/tools.py": _SHELL_TOOL + _FETCH,
        "examples/bot/__init__.py": "",
        "examples/bot/agents/__init__.py": "def run_shell(cmd):\n    return cmd\n",
        "main.py": "from agents import run_shell, fetch\n"
                   "from langgraph.prebuilt import create_react_agent\n"
                   "agent = create_react_agent(model, [fetch, run_shell])\n",
    })
    assert "tool-injection" in _rules(scan_path(root), "run_shell")


def test_package_dir_rule_decides_without_a_src_layout(tmp_path):
    root = _tree(tmp_path, {
        "lib/agents/__init__.py": "from .tools import run_shell, fetch\n",
        "lib/agents/tools.py": _SHELL_TOOL + _FETCH,
        "examples/bot/__init__.py": "",
        "examples/bot/agents/__init__.py": "def run_shell(cmd):\n    return cmd\n",
        "main.py": "from agents import run_shell, fetch\n"
                   "from langgraph.prebuilt import create_react_agent\n"
                   "agent = create_react_agent(model, [fetch, run_shell])\n",
    })
    assert "tool-injection" in _rules(scan_path(root), "run_shell")


def test_a_tool_shared_by_agents_in_two_files_is_reported_once(tmp_path):
    (tmp_path / "tools.py").write_text(
        "import subprocess\nfrom langchain_core.tools import tool\n\n@tool\n"
        'def run(cmd: str) -> str:\n    """Run."""\n'
        "    return subprocess.run(cmd, shell=True).stdout\n"
    )
    for name in ("agent_a.py", "agent_b.py"):
        (tmp_path / name).write_text(
            "from langgraph.prebuilt import create_react_agent\nfrom tools import run\n"
            "agent = create_react_agent(model, [run])\n"
        )
    findings = [(f.rule_id, f.sink_id) for f in scan_path(tmp_path).findings]
    assert findings.count(("tool-injection", "run")) == 1
