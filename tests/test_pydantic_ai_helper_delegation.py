"""Pydantic AI delegation that 1.7.0 missed in silence (roadmap Phase 8a).

1. A tool body that runs another agent through a helper (`return ask_worker(page)` with
   `def ask_worker(t): return worker.run_sync(t).output`): helpers are followed the way
   `_scan_body` follows them (bare names, imported functions; visited set; the
   `_MAX_INTERPROC_FUNCS` bound), with the tool body's local / imported / weak-ref rules.
2. A dotted module path (`import pkg.mod` then `pkg.mod.worker.run_sync(...)`): delegates only
   when the project index resolves `pkg.mod.worker` to a binding in a scanned module; a
   library-looking chain (`anyio.lowlevel.x.run`) stays silent, with no ref and no gap.

The oracle for each positive case is the same agents with the run written in the tool body,
which 1.7.0 already reports.
"""

import os
import subprocess
import sys
from pathlib import Path

from agent_boundary_scan.extraction import parse_python_source
from agent_boundary_scan.extraction.common import _MAX_INTERPROC_FUNCS
from agent_boundary_scan.extraction.project import ProjectIndex
from agent_boundary_scan.ir import EdgeKind
from agent_boundary_scan.pipeline import scan_path

_WORKER = '''import subprocess
from pydantic_ai import Agent

worker = Agent("openai:gpt-5")


@worker.tool_plain
def run_shell(cmd: str) -> str:
    """Run a shell command."""
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
'''

_BOSS = '''
boss = Agent("openai:gpt-5")


@boss.tool_plain
def fetch_and_delegate(url: str) -> str:
    """Fetch a page and hand it to the worker."""
    return {call}
'''

_PATH = ("fetch_and_delegate", "worker", "run_shell")


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, source in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(source, encoding="utf-8")
    return root


def _one_file(call: str, helpers: str = "") -> str:
    """Worker, helpers and boss in one file; the boss's tool returns `call`."""
    return _WORKER + "import requests\n\n" + helpers + _BOSS.format(call=call)


def _paths(result) -> list[tuple[str, ...]]:
    return sorted(tuple(f.path) for f in result.findings if f.rule_id == "confused-deputy")


def _calls(root: Path, entry: str) -> set[tuple[str, str]]:
    """CALL edges the parsers record for `entry`, inside a scan of `root` (imports resolve)."""
    project = ProjectIndex(root, sorted(root.rglob("*.py")))
    result = parse_python_source(root / entry, project=project)
    return {(e.source, e.target) for e in result.edges if e.kind is EdgeKind.CALL}


def _delegates(root: Path, entry: str) -> bool:
    return any(source == "fetch_and_delegate" for source, _ in _calls(root, entry))


def _gaps(result, kind: str) -> list[tuple[str, str, int | None]]:
    return [(u.detail, Path(u.file).name if u.file else None, u.line)
            for u in result.unresolved if u.kind == kind]


def _line_of(source: str, marker: str) -> int:
    lines = [i for i, text in enumerate(source.splitlines(), 1) if marker in text]
    assert len(lines) == 1, (marker, lines)
    return lines[0]


# --------------------------------------------------------------------------- 1. helpers


def test_control_the_run_in_the_tool_body_is_found(tmp_path):
    root = _tree(tmp_path, {"app.py": _one_file("worker.run_sync(requests.get(url).text).output")})
    assert _PATH in _paths(scan_path(root))


def test_a_helper_in_the_same_file(tmp_path):
    helpers = "def ask_worker(t: str) -> str:\n    return worker.run_sync(t).output\n"
    root = _tree(tmp_path, {"app.py": _one_file("ask_worker(requests.get(url).text)", helpers)})
    result = scan_path(root)
    assert _calls(root, "app.py") == {("fetch_and_delegate", "worker")}
    assert _PATH in _paths(result)


def test_a_nested_helper_chain_of_two_hops(tmp_path):
    helpers = (
        "def ask_worker(t: str) -> str:\n    return worker.run_sync(t).output\n\n"
        "def summarize(page: str) -> str:\n    return ask_worker(page[:4000])\n"
    )
    root = _tree(tmp_path, {"app.py": _one_file("summarize(requests.get(url).text)", helpers)})
    assert _PATH in _paths(scan_path(root))


def test_iter_on_a_local_agent_in_a_helper(tmp_path):
    # `.iter` counts for a local agent, in a helper as in the body.
    helpers = "def ask_worker(t: str):\n    return worker.iter(t)\n"
    root = _tree(tmp_path, {"app.py": _one_file("ask_worker(requests.get(url).text)", helpers)})
    assert _PATH in _paths(scan_path(root))


def test_a_helper_running_an_imported_agent(tmp_path):
    # The helper is local; the agent it runs is imported (a weak D35 ref, resolved into the scan).
    main = ("import requests\nfrom pydantic_ai import Agent\nfrom workers import worker\n\n"
            "def ask_worker(t: str) -> str:\n    return worker.run_sync(t).output\n"
            + _BOSS.format(call="ask_worker(requests.get(url).text)"))
    root = _tree(tmp_path, {"workers.py": _WORKER, "main.py": main})
    assert _PATH in _paths(scan_path(root))


def test_a_helper_calling_a_non_agent_run_does_not_delegate(tmp_path):
    helpers = ("def ask_worker(t: str) -> str:\n"
               "    return subprocess.run(t, shell=False, capture_output=True).stdout\n")
    root = _tree(tmp_path, {"app.py": _one_file("ask_worker(requests.get(url).text)", helpers)})
    result = scan_path(root)
    assert not _delegates(root, "app.py")
    assert _gaps(result, "cross_file_agent") == []


def test_recursive_helpers_terminate_and_still_delegate(tmp_path):
    helpers = (
        "def ping(t: str, n: int) -> str:\n    return pong(t, n - 1) if n else ping(t, 0)\n\n"
        "def pong(t: str, n: int) -> str:\n"
        "    return worker.run_sync(t).output if n < 0 else ping(t, n)\n"
    )
    root = _tree(tmp_path, {"app.py": _one_file("ping(requests.get(url).text, 3)", helpers)})
    assert _PATH in _paths(scan_path(root))


def _chain(length: int) -> str:
    """h1 -> h2 -> ... -> h<length>, which runs the worker."""
    out = [f"def h{i}(t: str) -> str:\n    return h{i + 1}(t)\n" for i in range(1, length)]
    out.append(f"def h{length}(t: str) -> str:\n    return worker.run_sync(t).output\n")
    return "\n".join(out)


def test_the_helper_bound_reaches_the_last_helper_it_allows(tmp_path):
    # The tool body is the first function read, so the bound leaves room for N - 1 helpers.
    length = _MAX_INTERPROC_FUNCS - 1
    root = _tree(tmp_path, {"app.py": _one_file("h1(requests.get(url).text)", _chain(length))})
    result = scan_path(root)
    assert _PATH in _paths(result)
    assert _gaps(result, "analysis_limit") == []


def test_past_the_helper_bound_the_miss_is_a_gap(tmp_path):
    length = _MAX_INTERPROC_FUNCS
    source = _one_file("h1(requests.get(url).text)", _chain(length))
    root = _tree(tmp_path, {"app.py": source})
    result = scan_path(root)
    assert _PATH not in _paths(result)
    expected = (f"fetch_and_delegate: stopped after {_MAX_INTERPROC_FUNCS} helper functions",
                "app.py", _line_of(source, "def fetch_and_delegate"))
    assert _gaps(result, "analysis_limit") == [expected]  # one gap, not one per traversal


# --------------------------------------------------------------------------- helpers in other files


_HELPERS_WITH_AGENT = _WORKER + '''

def ask_worker(t: str) -> str:
    return relay(t)


def relay(t: str) -> str:
    return worker.run_sync(t).output
'''


def test_a_helper_imported_by_module_path_is_followed(tmp_path):
    # `import helpers; helpers.ask_worker(...)`: the agent is nameable here as `helpers.worker`.
    main = ("import requests\nimport helpers\nfrom pydantic_ai import Agent\n"
            + _BOSS.format(call="helpers.ask_worker(requests.get(url).text)"))
    root = _tree(tmp_path, {"helpers.py": _HELPERS_WITH_AGENT, "main.py": main})
    result = scan_path(root)
    assert _PATH in _paths(result)
    assert _gaps(result, "cross_file_agent") == []


def test_a_helper_imported_by_name_whose_agent_this_file_also_imports(tmp_path):
    helpers = ("from workers import worker\n\n"
               "def ask_worker(t: str) -> str:\n    return worker.run_sync(t).output\n")
    main = ("import requests\nfrom pydantic_ai import Agent\nfrom helpers import ask_worker\n"
            "from workers import worker\n\nprint(worker)\n"
            + _BOSS.format(call="ask_worker(requests.get(url).text)"))
    root = _tree(tmp_path, {"workers.py": _WORKER, "helpers.py": helpers, "main.py": main})
    result = scan_path(root)
    assert _PATH in _paths(result)
    assert _gaps(result, "cross_file_agent") == []


def test_a_helper_imported_by_name_whose_agent_this_file_cannot_name_delegates(tmp_path):
    # `from helpers import ask_worker`: the worker is bound in helpers.py, which this file never
    # names. 8a reported a `cross_file_agent` gap here; since 8b the ref is resolved in the
    # helper's module (`AgentRef.module`), so it is a real edge.
    main = ("import requests\nfrom pydantic_ai import Agent\nfrom helpers import ask_worker\n"
            + _BOSS.format(call="ask_worker(requests.get(url).text)"))
    root = _tree(tmp_path, {"helpers.py": _HELPERS_WITH_AGENT, "main.py": main})
    project = ProjectIndex(root, sorted(root.rglob("*.py")))
    parsed = parse_python_source(root / "main.py", project=project)
    key = f"worker@{root / 'helpers.py'}"
    assert [(r.key, r.weak) for r in parsed.agent_refs] == [(key, False)]
    assert {(e.source, e.target) for e in parsed.edges if e.kind is EdgeKind.CALL} == {
        ("fetch_and_delegate", key)}
    result = scan_path(root)
    assert _PATH in _paths(result)
    assert _gaps(result, "cross_file_agent") == []
    assert _gaps(result, "undeclared_node") == []


def test_a_helper_ref_resolves_in_its_module_not_in_the_tool_file(tmp_path):
    # The tool file binds its own, harmless `worker`; the helper's `worker` must still be the
    # helpers.py agent (and the local one must not take the edge).
    main = ("import requests\nfrom pydantic_ai import Agent\nfrom helpers import ask_worker\n\n"
            "worker = Agent('openai:gpt-5')\n"
            + _BOSS.format(call="ask_worker(requests.get(url).text)"))
    root = _tree(tmp_path, {"helpers.py": _HELPERS_WITH_AGENT, "main.py": main})
    result = scan_path(root)
    assert any(f.path[:2] == ["fetch_and_delegate", "worker@helpers.py"]
               and f.path[-1] == "run_shell" for f in result.findings
               if f.rule_id == "confused-deputy")
    assert _gaps(result, "cross_file_agent") == []


def test_a_helper_running_the_tool_files_own_agent(tmp_path):
    # The helper imports the agent back from the tool's file: the edge reaches that one node.
    helpers = ("from main import worker\n\n"
               "def ask_worker(t: str) -> str:\n    return worker.run_sync(t).output\n")
    main = (_WORKER + "import requests\nfrom helpers import ask_worker\n"
            + _BOSS.format(call="ask_worker(requests.get(url).text)"))
    root = _tree(tmp_path, {"helpers.py": helpers, "main.py": main})
    result = scan_path(root)
    assert _PATH in _paths(result)
    assert not any("@" in step for f in result.findings for step in f.path)
    assert _gaps(result, "cross_file_agent") == []


def test_a_helper_ref_to_a_scanned_non_agent_is_a_gap_at_the_tool(tmp_path):
    # D35's rule for a weak ref that resolves into the scanned code but is not an agent, through
    # a helper too: one `cross_file_agent`, at the tool's def in the recording file.
    store = "class Client:\n    def run(self, t):\n        return t\n\nclient = Client()\n"
    helpers = ("from store import client\n\n"
               "def query(t: str) -> str:\n    return client.run(t)\n")
    main = ("import requests\nfrom pydantic_ai import Agent\nfrom helpers import query\n"
            + _BOSS.format(call="query(requests.get(url).text)"))
    root = _tree(tmp_path, {"store.py": store, "helpers.py": helpers, "main.py": main})
    result = scan_path(root)
    assert _gaps(result, "cross_file_agent") == [
        ("client (in helpers.py): store.py:client is not an agent the scanner recognizes",
         "main.py", _line_of(main, "def fetch_and_delegate"))]
    assert _gaps(result, "undeclared_node") == []


def test_an_outside_object_run_in_an_imported_helper_is_silent(tmp_path):
    helpers = ("from sqlstore import conn\n\n"
               "def query(sql: str) -> str:\n    return conn.run(sql)\n")
    main = ("import requests\nfrom pydantic_ai import Agent\nfrom helpers import query\n"
            + _BOSS.format(call="query(requests.get(url).text)"))
    root = _tree(tmp_path, {"helpers.py": helpers, "main.py": main})
    result = scan_path(root)
    # A weak ref the parser records (resolved in helpers.py); outside the scanned code, the
    # pipeline drops its edge with no gap, as for a weak ref in a tool body.
    assert _calls(root, "main.py") == {("fetch_and_delegate", f"conn@{root / 'helpers.py'}")}
    assert not any("conn" in step for f in result.findings for step in f.path)
    assert _gaps(result, "cross_file_agent") == []
    assert _gaps(result, "undeclared_node") == []


def test_a_star_imported_name_no_module_binds_is_silent_in_an_imported_helper(tmp_path):
    # As for a weak ref in a tool body: a name neither bound nor imported by the helper's module
    # (it may come from the star import) is not an `unresolved_import` gap.
    helpers = ("from lib import *\n\n"
               "def query(sql: str) -> str:\n    return conn.run(sql)\n")
    main = ("import requests\nfrom pydantic_ai import Agent\nfrom helpers import query\n"
            + _BOSS.format(call="query(requests.get(url).text)"))
    root = _tree(tmp_path, {"lib.py": "X = 1\n", "helpers.py": helpers, "main.py": main})
    result = scan_path(root)
    assert not any("conn" in step for f in result.findings for step in f.path)
    assert [u for u in result.unresolved if "conn" in u.detail] == []


# --------------------------------------------------------------------------- 2. dotted module paths


_DOTTED_MAIN = ("import requests\nimport pkg.mod\nfrom pydantic_ai import Agent\n"
                + _BOSS.format(call="{call}"))


def _dotted(tmp_path, call: str, mod: str, init: bool = True) -> Path:
    files = {"main.py": _DOTTED_MAIN.format(call=call), "pkg/mod.py": mod}
    if init:
        files["pkg/__init__.py"] = ""
    return _tree(tmp_path, files)


def test_a_dotted_module_path_to_a_scanned_agent_delegates(tmp_path):
    root = _dotted(tmp_path, "pkg.mod.worker.run_sync(requests.get(url).text).output", _WORKER)
    result = scan_path(root)
    assert _PATH in _paths(result)
    assert _gaps(result, "cross_file_agent") == []


def test_a_dotted_module_path_through_a_namespace_package(tmp_path):
    root = _dotted(tmp_path, "pkg.mod.worker.run_sync(requests.get(url).text).output", _WORKER,
                   init=False)
    assert _PATH in _paths(scan_path(root))


def test_a_dotted_module_path_in_a_helper(tmp_path):
    main = ("import requests\nimport pkg.mod\nfrom pydantic_ai import Agent\n\n"
            "def ask(t: str) -> str:\n    return pkg.mod.worker.run_sync(t).output\n"
            + _BOSS.format(call="ask(requests.get(url).text)"))
    root = _tree(tmp_path, {"main.py": main, "pkg/__init__.py": "", "pkg/mod.py": _WORKER})
    assert _PATH in _paths(scan_path(root))


def test_a_dotted_path_to_a_scanned_non_agent_is_a_gap(tmp_path):
    # D35's rule for a weak ref that resolves into the scanned code but is not an agent: report
    # it (`cross_file_agent`), since the scanner cannot tell what it runs. The parser records
    # the weak ref and its edge; the pipeline drops the edge, and the gap stands in for it.
    mod = "class Client:\n    def run(self, t):\n        return t\n\nclient = Client()\n"
    root = _dotted(tmp_path, "pkg.mod.client.run(requests.get(url).text)", mod)
    result = scan_path(root)
    assert _calls(root, "main.py") == {("fetch_and_delegate", "pkg.mod.client")}
    assert not any("pkg.mod.client" in f.path for f in result.findings)
    assert [u.detail for u in result.unresolved if u.kind == "undeclared_node"] == []
    assert _gaps(result, "cross_file_agent") == [
        ("pkg.mod.client: pkg/mod.py:client is not an agent the scanner recognizes",
         "main.py", _line_of(_DOTTED_MAIN, "return {call}"))]


def test_a_dotted_path_the_scanned_module_does_not_bind_stays_silent(tmp_path):
    # Approved scope: a longer chain that does not resolve to a scanned binding keeps 1.7.0's
    # silence (no new weak refs, no new gaps).
    root = _dotted(tmp_path, "pkg.mod.missing.run(requests.get(url).text)", _WORKER)
    result = scan_path(root)
    assert not _delegates(root, "main.py")
    assert [u for u in result.unresolved if "missing" in u.detail] == []


def test_an_unresolved_dotted_chain_in_an_imported_helper_stays_silent(tmp_path):
    # The approved silence holds in a helper from another file too: no gap from the index.
    helpers = ("import pkg.mod\n\n"
               "def query(t: str) -> str:\n    return pkg.mod.missing.run(t)\n")
    main = ("import requests\nfrom pydantic_ai import Agent\nfrom helpers import query\n"
            + _BOSS.format(call="query(requests.get(url).text)"))
    root = _tree(tmp_path, {"helpers.py": helpers, "main.py": main, "pkg/__init__.py": "",
                            "pkg/mod.py": _WORKER})
    result = scan_path(root)
    assert not _delegates(root, "main.py")
    assert [u for u in result.unresolved if "missing" in u.detail] == []


def test_an_unscanned_library_chain_is_silent(tmp_path):
    main = ("import requests\nimport anyio.lowlevel\nfrom pydantic_ai import Agent\n"
            + _BOSS.format(call="anyio.lowlevel.x.run(requests.get(url).text)"))
    root = _tree(tmp_path, {"main.py": main})
    result = scan_path(root)
    assert not _delegates(root, "main.py")
    assert [u for u in result.unresolved if "anyio" in u.detail] == []


def test_a_standalone_parse_resolves_no_dotted_path(tmp_path):
    from agent_boundary_scan.extraction.pydantic_ai import parse_pydantic_ai_source

    root = _dotted(tmp_path, "pkg.mod.worker.run_sync(requests.get(url).text).output", _WORKER)
    result = parse_pydantic_ai_source(root / "main.py")  # no project index: nothing to resolve
    assert result.agent_refs == []
    assert not any(e.kind is EdgeKind.CALL for e in result.edges)


# --------------------------------------------------------------------------- determinism


def test_output_is_deterministic_across_hash_seeds(tmp_path):
    helpers = _HELPERS_WITH_AGENT.replace(_WORKER, "from workers import worker\n")
    main = ("import requests\nimport pkg.mod\nimport helpers\nfrom pydantic_ai import Agent\n"
            "from helpers import relay\n\n"
            "def local(t: str) -> str:\n    return relay(t) + helpers.ask_worker(t)\n"
            + _BOSS.format(call="local(requests.get(url).text) + "
                                "pkg.mod.worker.run_sync(url).output"))
    root = _tree(tmp_path, {"workers.py": _WORKER, "helpers.py": helpers, "main.py": main,
                            "pkg/__init__.py": "", "pkg/mod.py": _WORKER})
    outputs = []
    for seed in ("0", "1", "12345"):
        proc = subprocess.run(
            [sys.executable, "-m", "agent_boundary_scan.cli", "scan", str(root), "-f", "json"],
            capture_output=True, text=True, timeout=120,
            env={**os.environ, "PYTHONHASHSEED": seed},
        )
        assert proc.returncode in (0, 1), proc.stderr
        outputs.append(proc.stdout)
    assert outputs[0] == outputs[1] == outputs[2]
    assert '"fetch_and_delegate"' in outputs[0]


def test_a_helper_ref_and_an_imported_ref_of_the_same_name_stay_apart(tmp_path):
    # One tool runs helpers.py's `worker` through a helper, a later one (tools are read in name
    # order) runs the `worker` this file imports from workers.py: two refs, both edges kept.
    main = ("import requests\nfrom pydantic_ai import Agent\nfrom helpers import ask_worker\n"
            "from workers import worker\n"
            + _BOSS.format(call="ask_worker(requests.get(url).text)")
            + "\n\n@boss.tool_plain\ndef then_direct(url: str) -> str:\n"
              '    """Hand the page to the other worker."""\n'
              "    return worker.run_sync(requests.get(url).text).output\n")
    root = _tree(tmp_path, {"helpers.py": _HELPERS_WITH_AGENT, "workers.py": _WORKER,
                            "main.py": main})
    project = ProjectIndex(root, sorted(root.rglob("*.py")))
    parsed = parse_python_source(root / "main.py", project=project)
    assert sorted(r.key for r in parsed.agent_refs) == sorted(
        ["worker", f"worker@{root / 'helpers.py'}"])
    result = scan_path(root)
    paths = _paths(result)
    assert ("then_direct", "worker", "run_shell") in paths, paths
    assert ("fetch_and_delegate", "worker@helpers.py", "run_shell@helpers.py") in paths, paths
    assert _gaps(result, "undeclared_node") == []
    assert _gaps(result, "cross_file_agent") == []


def test_merging_parsers_keeps_a_helper_ref_beside_another_parsers_ref_of_the_name(tmp_path):
    # The CrewAI parser records `worker` (imported, a crew member); the Pydantic AI parser
    # records helpers.py's `worker` for a helper's run. The merge keeps both (by key).
    crew_worker = ('from crewai import Agent\n\nworker = Agent(role="w", goal="g", '
                   'backstory="b")\n')
    main = ("import requests\nfrom pydantic_ai import Agent\nfrom crewai import Crew\n"
            "from helpers import ask_worker\nfrom crew_workers import worker\n\n"
            "crew = Crew(agents=[worker], tasks=[])\n"
            + _BOSS.format(call="ask_worker(requests.get(url).text)"))
    root = _tree(tmp_path, {"helpers.py": _HELPERS_WITH_AGENT, "crew_workers.py": crew_worker,
                            "main.py": main})
    project = ProjectIndex(root, sorted(root.rglob("*.py")))
    parsed = parse_python_source(root / "main.py", project=project)
    assert sorted(r.key for r in parsed.agent_refs) == sorted(
        ["worker", f"worker@{root / 'helpers.py'}"])
    result = scan_path(root)
    assert _PATH in _paths(result)  # helpers.py's worker is pulled first, so it keeps its id
    assert _gaps(result, "undeclared_node") == []
