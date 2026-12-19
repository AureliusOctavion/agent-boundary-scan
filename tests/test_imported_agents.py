"""Phase 6c: Python follows imported agents (D35).

Acceptance tests written from the 6c spec and from each framework's semantics, not from the code.
An agent imported from another scanned file runs with its own tools when the importing agent hands
off to it (OpenAI Agents), transfers to it as a sub-agent or calls it through `AgentTool` (Google
ADK), delegates to it as a crew coworker (CrewAI), shares a team conversation with it (AutoGen), or
runs it from a tool body (Pydantic AI). So untrusted data entering the importing file can reach the
imported agent's privileged sink: a real confused-deputy path, which must be found as if the agent
were defined in the importing file. What cannot be followed is exactly one `cross_file_agent` gap
per failed reference, never a silent drop and never an `undeclared_node` for the same name.

Expected paths were checked against same-file equivalents of each shape (the importing and the
imported file concatenated), the oracle the pull is meant to reproduce.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent_boundary_scan.pipeline import scan_path

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
_VULN = _FIXTURES / "vulnerable"
_SAFE = _FIXTURES / "safe"

_RESOLUTION_GAPS = ("undeclared_node", "cross_file_agent")


# --------------------------------------------------------------------------- helpers


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, source in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(source, encoding="utf-8")
    return root


def _paths(result, rule: str = "confused-deputy") -> list[tuple[str, ...]]:
    return sorted(tuple(f.path) for f in result.findings if f.rule_id == rule)


def _gaps(result, kind: str) -> list:
    return [u for u in result.unresolved if u.kind == kind]


def _resolution_gaps(result) -> list[tuple[str, str]]:
    return [(u.kind, u.detail) for u in result.unresolved if u.kind in _RESOLUTION_GAPS]


def _line_of(source: str, marker: str) -> int:
    """1-based line of the only line containing `marker`."""
    lines = [i for i, text in enumerate(source.splitlines(), 1) if marker in text]
    assert len(lines) == 1, (marker, lines)
    return lines[0]


def _scan_cli(target: Path, seed: str = "0", timeout: int = 120) -> tuple[int, str]:
    """Scan in a child process: a hang fails the test instead of the whole suite."""
    proc = subprocess.run(
        [sys.executable, "-m", "agent_boundary_scan.cli", "scan", str(target), "-f", "json"],
        capture_output=True, text=True, timeout=timeout,
        env={**os.environ, "PYTHONHASHSEED": seed},
    )
    return proc.returncode, proc.stdout


# --------------------------------------------------------------------------- per-framework fixtures

# fixture dir -> (entry file, the cross-file confused-deputy path: main's source -> main's agent ->
# [main's delegating tool ->] imported agent -> imported agent's sink)
FRAMEWORKS = {
    "imported_agents_openai": (
        "support_desk.py", ("fetch_ticket", "triage", "ops_agent", "run_diagnostic"),
    ),
    "imported_agents_adk": (
        "coordinator.py", ("fetch_ticket", "root_agent", "ops_agent", "run_diagnostic"),
    ),
    "imported_agents_crewai": (  # coworker edge: lead allows delegation
        "support_crew.py", ("fetch_ticket", "lead", "ops_engineer", "run_diagnostic"),
    ),
    "imported_agents_autogen": (  # team edge: shared conversation
        "support_team.py", ("fetch_ticket", "triage", "ops_agent", "run_diagnostic"),
    ),
    "imported_agents_pydantic_ai": (  # tool body runs the imported agent
        "assistant.py",
        ("fetch_ticket", "support", "escalate_to_ops", "ops_agent", "run_diagnostic"),
    ),
}


@pytest.mark.parametrize("fixture", sorted(FRAMEWORKS))
def test_directory_scan_finds_the_cross_file_path(fixture):
    result = scan_path(_VULN / fixture)
    assert FRAMEWORKS[fixture][1] in _paths(result), _paths(result)
    assert _resolution_gaps(result) == []


@pytest.mark.parametrize("fixture", sorted(FRAMEWORKS))
def test_single_file_scan_of_the_entry_pulls_from_its_directory(fixture):
    entry, path = FRAMEWORKS[fixture]
    result = scan_path(_VULN / fixture / entry)
    assert path in _paths(result), _paths(result)
    assert _resolution_gaps(result) == []


@pytest.mark.parametrize("fixture", sorted(FRAMEWORKS))
def test_cross_file_paths_score_like_the_same_file_equivalent(fixture, tmp_path):
    # Differential oracle: concatenating the two files gives the same agent graph in one file.
    # The pull must not change what is found or how it is scored (D35 changes reach, not scoring).
    entry, _ = FRAMEWORKS[fixture]
    root = _VULN / fixture
    worker = (root / "ops_agents.py").read_text(encoding="utf-8")
    main = "".join(
        line for line in (root / entry).read_text(encoding="utf-8").splitlines(keepends=True)
        if not line.startswith("from ops_agents import")
    )
    merged = _tree(tmp_path, {"app.py": worker + "\n" + main}) / "app.py"

    def scored(result):
        return sorted(
            (tuple(f.path), f.severity.value) for f in result.findings
            if f.rule_id == "confused-deputy"
        )

    expected = scored(scan_path(merged))
    assert expected, "oracle found nothing: the fixture is wrong"
    assert scored(scan_path(root)) == expected


# --------------------------------------------------------------------------- positions

_OAI_WORKERS = '''\
import subprocess

from agents import Agent, function_tool


@function_tool
def run_shell(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


worker = Agent(name="worker", tools=[run_shell])
'''


def _oai_main(body: str, imports: str = "from workers import worker") -> str:
    return (
        "import requests\n"
        "from agents import Agent, function_tool, handoff\n"
        f"{imports}\n"
        "\n\n"
        "@function_tool\n"
        "def fetch(url: str) -> str:\n"
        "    return requests.get(url).text\n"
        "\n\n"
        f"{body}\n"
    )


_OAI_DIRECT = ("fetch", "triage", "worker", "run_shell")

OPENAI_POSITIONS = {
    "handoffs": ('triage = Agent(name="triage", tools=[fetch], handoffs=[worker])', _OAI_DIRECT),
    "handoff()": (
        'triage = Agent(name="triage", tools=[fetch], handoffs=[handoff(worker)])', _OAI_DIRECT,
    ),
    "assigned": (
        'triage = Agent(name="triage", tools=[fetch])\ntriage.handoffs = [worker]', _OAI_DIRECT,
    ),
    "append": (
        'triage = Agent(name="triage", tools=[fetch], handoffs=[])\n'
        "triage.handoffs.append(worker)",
        _OAI_DIRECT,
    ),
    "extend": (
        'triage = Agent(name="triage", tools=[fetch], handoffs=[])\n'
        "triage.handoffs.extend([worker])",
        _OAI_DIRECT,
    ),
    "as_tool": (  # the tool node delegates to the imported agent (D27)
        'triage = Agent(name="triage", tools=[fetch, worker.as_tool(tool_name="work", '
        'tool_description="Run ops work")])',
        ("fetch", "triage", "work", "worker", "run_shell"),
    ),
}


@pytest.mark.parametrize("position", sorted(OPENAI_POSITIONS))
def test_openai_every_position_follows_the_imported_agent(tmp_path, position):
    body, expected = OPENAI_POSITIONS[position]
    root = _tree(tmp_path, {"workers.py": _OAI_WORKERS, "main.py": _oai_main(body)})
    result = scan_path(root)
    assert expected in _paths(result), _paths(result)
    assert _resolution_gaps(result) == []


_ADK_WORKERS = '''\
import subprocess

from google.adk.agents import Agent


def run_shell(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


worker = Agent(name="worker", model="gemini-2.0-flash", tools=[run_shell])
'''

_ADK_MAIN = '''\
import requests
from google.adk.agents import Agent
from google.adk.tools.agent_tool import AgentTool

from workers import worker


def fetch(url: str) -> str:
    return requests.get(url).text


'''

ADK_POSITIONS = {
    "sub_agents": 'root = Agent(name="root", model="m", tools=[fetch], sub_agents=[worker])',
    "AgentTool": 'root = Agent(name="root", model="m", tools=[fetch, AgentTool(agent=worker)])',
    "AgentTool variable": (
        "worker_tool = AgentTool(agent=worker)\n"
        'root = Agent(name="root", model="m", tools=[fetch, worker_tool])'
    ),
}


@pytest.mark.parametrize("position", sorted(ADK_POSITIONS))
def test_adk_every_position_follows_the_imported_agent(tmp_path, position):
    root = _tree(tmp_path, {
        "workers.py": _ADK_WORKERS,
        "main.py": _ADK_MAIN + ADK_POSITIONS[position] + "\n",
    })
    result = scan_path(root)
    assert ("fetch", "root", "worker", "run_shell") in _paths(result), _paths(result)
    # ADK no longer reports cross_file_agent at extraction for a resolvable import.
    assert _resolution_gaps(result) == []


_AUTOGEN_WORKERS = '''\
import subprocess

from autogen_agentchat.agents import AssistantAgent


def run_shell(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


worker = AssistantAgent("worker", model_client=None, tools=[run_shell])
'''

_AUTOGEN_MAIN = '''\
import requests
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import (
    DiGraphBuilder,
    GraphFlow,
    RoundRobinGroupChat,
    SelectorGroupChat,
)

from workers import worker


def fetch(url: str) -> str:
    return requests.get(url).text


lead = AssistantAgent("lead", model_client=None, tools=[fetch])
'''

AUTOGEN_TEAMS = {
    "RoundRobinGroupChat": "team = RoundRobinGroupChat([lead, worker])",
    "RoundRobinGroupChat participants=": "team = RoundRobinGroupChat(participants=[lead, worker])",
    "SelectorGroupChat": "team = SelectorGroupChat([lead, worker], model_client=None)",
    "DiGraphBuilder": (
        "builder = DiGraphBuilder()\n"
        "builder.add_node(lead)\n"
        "builder.add_node(worker)\n"
        "builder.add_edge(lead, worker)\n"
        "flow = GraphFlow(builder.get_participants(), graph=builder.build())"
    ),
}


@pytest.mark.parametrize("team", sorted(AUTOGEN_TEAMS))
def test_autogen_an_imported_participant_joins_the_team(tmp_path, team):
    root = _tree(tmp_path, {
        "workers.py": _AUTOGEN_WORKERS,
        "main.py": _AUTOGEN_MAIN + AUTOGEN_TEAMS[team] + "\n",
    })
    result = scan_path(root)
    assert ("fetch", "lead", "worker", "run_shell") in _paths(result), _paths(result)
    assert _resolution_gaps(result) == []


def test_autogen_an_unknown_participant_is_reported_not_dropped(tmp_path):
    # Today an unknown team member is dropped silently; no silent drop may remain.
    root = _tree(tmp_path, {
        "main.py": _AUTOGEN_MAIN.replace("from workers import worker\n", "")
        + "team = RoundRobinGroupChat([lead, build_worker()])\n",
    })
    result = scan_path(root)
    dynamic = [u for u in result.unresolved if u.kind.startswith("dynamic_")]
    assert any(Path(u.file).name == "main.py" for u in dynamic), result.unresolved


_PYDANTIC_WORKERS = '''\
import subprocess

from pydantic_ai import Agent

worker = Agent("openai:gpt-4o")


@worker.tool_plain
def run_shell(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
'''

_PYDANTIC_MAIN = '''\
import requests
from pydantic_ai import Agent

from workers import worker

lead = Agent("openai:gpt-4o")


@lead.tool_plain
def fetch(url: str) -> str:
    return requests.get(url).text


'''

PYDANTIC_RUNS = {
    "run_sync": (
        "@lead.tool_plain\n"
        "def delegate(task: str) -> str:\n"
        "    return worker.run_sync(task).output\n"
    ),
    "run": (
        "@lead.tool_plain\n"
        "async def delegate(task: str) -> str:\n"
        "    return (await worker.run(task)).output\n"
    ),
    "run_stream": (
        "@lead.tool_plain\n"
        "async def delegate(task: str) -> str:\n"
        "    async with worker.run_stream(task) as result:\n"
        "        return await result.get_output()\n"
    ),
}


@pytest.mark.parametrize("call", sorted(PYDANTIC_RUNS))
def test_pydantic_ai_a_tool_running_an_imported_agent_delegates_to_it(tmp_path, call):
    root = _tree(tmp_path, {
        "workers.py": _PYDANTIC_WORKERS,
        "main.py": _PYDANTIC_MAIN + PYDANTIC_RUNS[call],
    })
    result = scan_path(root)
    # Today the path stops at `delegate`; it must continue into the imported agent.
    assert ("fetch", "lead", "delegate", "worker", "run_shell") in _paths(result), _paths(result)
    assert _resolution_gaps(result) == []


_CREW_RESEARCH = '''\
import requests
from crewai import Agent
from crewai.tools import tool


@tool("fetch")
def fetch(url: str) -> str:
    """Fetch a web page."""
    return requests.get(url).text


researcher = Agent(role="Researcher", goal="g", backstory="b", tools=[fetch],
                   allow_delegation=True)
'''

_CREW_MAIN = '''\
import subprocess

from crewai import Agent, Crew
from crewai.tools import tool

from research import researcher


@tool("run_shell")
def run_shell(cmd: str) -> str:
    """Run a shell command."""
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


operator = Agent(role="Operator", goal="g", backstory="b", tools=[run_shell])
'''


def test_crewai_an_imported_member_can_delegate_to_a_local_coworker(tmp_path):
    # The importing file cannot see the member's allow_delegation, so the spec is conservative:
    # the imported member gets CALL edges to every other member of the crew.
    root = _tree(tmp_path, {
        "research.py": _CREW_RESEARCH,
        "main.py": _CREW_MAIN + "crew = Crew(agents=[researcher, operator], tasks=[])\n",
    })
    result = scan_path(root)
    assert ("fetch", "researcher", "operator", "run_shell") in _paths(result), _paths(result)
    assert _resolution_gaps(result) == []


def test_crewai_an_unknown_member_is_reported_not_dropped(tmp_path):
    root = _tree(tmp_path, {
        "main.py": _CREW_MAIN + "crew = Crew(agents=[operator, build_agent()], tasks=[])\n",
    })
    result = scan_path(root)
    dynamic = [u for u in result.unresolved if u.kind.startswith("dynamic_")]
    assert any(Path(u.file).name == "main.py" for u in dynamic), result.unresolved


# --------------------------------------------------------------------------- import spellings

IMPORT_SPELLINGS = {
    "alias": ({}, "from workers import worker as w", "w"),
    "module": ({}, "import workers", "workers.worker"),
    "module alias": ({}, "import workers as wk", "wk.worker"),
    "module from package": (
        {"pkg/__init__.py": ""}, "from pkg import workers", "workers.worker",
    ),
    "package re-export": (
        {"pkg/__init__.py": "from pkg.workers import worker\n"}, "from pkg import worker", "worker",
    ),
    "package relative re-export": (
        {"pkg/__init__.py": "from .workers import worker\n"}, "from pkg import worker", "worker",
    ),
}


@pytest.mark.parametrize("spelling", sorted(IMPORT_SPELLINGS))
def test_every_import_spelling_resolves(tmp_path, spelling):
    extra, imports, name = IMPORT_SPELLINGS[spelling]
    in_pkg = "pkg/__init__.py" in extra
    files = {
        **extra,
        ("pkg/workers.py" if in_pkg else "workers.py"): _OAI_WORKERS,
        "main.py": _oai_main(
            f'triage = Agent(name="triage", tools=[fetch], handoffs=[{name}])', imports=imports,
        ),
    }
    result = scan_path(_tree(tmp_path, files))
    # Pulled nodes keep the defining file's ids, whatever the importing file calls them.
    assert _OAI_DIRECT in _paths(result), _paths(result)
    assert _resolution_gaps(result) == []


# --------------------------------------------------------------------------- chains and cycles


def _chain(depth: int) -> dict[str, str]:
    """main.py's triage -> agent1 (a1.py) -> ... -> agent<depth> (a<depth>.py), whose tool runs a
    shell: `depth` imported agents, each pulled one level deeper than the last."""
    files = {
        "main.py": _oai_main(
            'triage = Agent(name="triage", tools=[fetch], handoffs=[agent1])',
            imports="from a1 import agent1",
        ),
    }
    for i in range(1, depth):
        files[f"a{i}.py"] = (
            "from agents import Agent\n"
            f"from a{i + 1} import agent{i + 1}\n\n"
            f'agent{i} = Agent(name="agent{i}", handoffs=[agent{i + 1}])\n'
        )
    files[f"a{depth}.py"] = _OAI_WORKERS.replace(
        'worker = Agent(name="worker"', f'agent{depth} = Agent(name="agent{depth}"'
    )
    return files


@pytest.mark.parametrize("single_file", [False, True], ids=["directory", "single file"])
def test_a_two_level_chain_across_three_files_reaches_the_leaf_sink(tmp_path, single_file):
    root = _tree(tmp_path, {
        "main.py": _oai_main(
            'triage = Agent(name="triage", tools=[fetch], handoffs=[mid])',
            imports="from mid import mid",
        ),
        "mid.py": 'from agents import Agent\nfrom leaf import leaf\n\n'
                  'mid = Agent(name="mid", handoffs=[leaf])\n',
        "leaf.py": _OAI_WORKERS.replace('worker = Agent(name="worker"', 'leaf = Agent(name="leaf"'),
    })
    result = scan_path(root / "main.py" if single_file else root)
    assert ("fetch", "triage", "mid", "leaf", "run_shell") in _paths(result), _paths(result)
    assert _resolution_gaps(result) == []


def test_a_chain_of_exactly_five_pulls_resolves(tmp_path):
    # The limit is 5 pulls deep: five imported agents in a row is within it.
    result = scan_path(_tree(tmp_path, _chain(5)))
    expected = ("fetch", "triage", "agent1", "agent2", "agent3", "agent4", "agent5", "run_shell")
    assert expected in _paths(result), _paths(result)
    assert _resolution_gaps(result) == []


def test_a_chain_deeper_than_five_is_a_gap_not_a_crash(tmp_path):
    root = _tree(tmp_path, _chain(8))
    code, out = _scan_cli(root)
    assert code in (0, 1), out
    report = json.loads(out)
    deeper = [u for u in report["unresolved"] if u["kind"] == "cross_file_agent"]
    assert any("nested deeper than 5" in u["detail"] for u in deeper), report["unresolved"]
    assert not [u for u in report["unresolved"] if u["kind"] == "undeclared_node"]


_CYCLE_OPS = '''\
import subprocess

from agents import Agent, function_tool


@function_tool
def run_shell(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


ops = Agent(name="ops", tools=[run_shell])
'''

# alpha (a.py) hands off to beta (b.py), which hands back to alpha imported from a.py; beta can
# reach a shell through ops. The agents in the cycle hold no tools here; a cross-file loop between
# agents that have tools is fixtures/vulnerable/handoff_loop_with_tools_cross_file (D38).
_CYCLES = {
    "direct": {
        "b.py": _CYCLE_OPS + "\nfrom a import alpha\n\n"
                'beta = Agent(name="beta", handoffs=[ops, alpha])\n',
    },
    "append": {
        "b.py": _CYCLE_OPS + "\nfrom a import alpha\n\n"
                'beta = Agent(name="beta", handoffs=[ops])\nbeta.handoffs.append(alpha)\n',
    },
    "through a third file": {
        "c.py": "from a import alpha  # re-exported\n",
        "b.py": _CYCLE_OPS + "\nfrom c import alpha\n\n"
                'beta = Agent(name="beta", handoffs=[ops, alpha])\n',
    },
}


@pytest.mark.parametrize("shape", sorted(_CYCLES))
def test_a_cross_file_cycle_is_cyclic_delegation_and_terminates(tmp_path, shape):
    root = _tree(tmp_path, {
        "a.py": 'from agents import Agent\n\nfrom b import beta\n\n'
                'alpha = Agent(name="alpha", handoffs=[beta])\n',
        **_CYCLES[shape],
    })
    code, out = _scan_cli(root)
    assert code in (0, 1), out
    report = json.loads(out)
    cycles = [set(f["nodes_involved"]) | set(f.get("path") or [])
              for f in report["findings"] if f["rule_id"] == "cyclic-delegation"]
    assert any({"alpha", "beta"} <= nodes for nodes in cycles), report["findings"]
    assert not [u for u in report["unresolved"] if u["kind"] in _RESOLUTION_GAPS]


# --------------------------------------------------------------------------- failures are gaps


def _single_gap(result, name: str):
    gaps = _gaps(result, "cross_file_agent")
    assert len(gaps) == 1, [(u.detail, u.file, u.line) for u in result.unresolved]
    assert _gaps(result, "undeclared_node") == [], result.unresolved
    # The dangling edges are dropped: the gap stands in for them.
    assert not [f for f in result.findings if name in f.path or name in f.nodes_involved]
    return gaps[0]


def test_an_agent_from_a_module_outside_the_scan_is_one_gap(tmp_path):
    main = _oai_main(
        'triage = Agent(name="triage", tools=[fetch], handoffs=[worker])',
        imports="from acme_agents import worker",
    )
    result = scan_path(_tree(tmp_path, {"main.py": main}))
    gap = _single_gap(result, "worker")
    assert Path(gap.file).name == "main.py"
    assert gap.line == _line_of(main, "handoffs=[worker]")
    assert gap.detail.startswith("worker:"), gap.detail
    assert "outside the scanned code" in gap.detail, gap.detail


def test_two_positions_naming_one_failed_ref_give_one_gap(tmp_path):
    main = _oai_main(
        'triage = Agent(name="triage", tools=[fetch, worker.as_tool(tool_name="work", '
        'tool_description="w")], handoffs=[worker])',
        imports="from acme_agents import worker",
    )
    result = scan_path(_tree(tmp_path, {"main.py": main}))
    _single_gap(result, "worker")


def test_a_single_file_scan_does_not_reach_a_sibling_directory(tmp_path):
    # D2 is unchanged: a single-file scan sees its own directory tree, not its parent's.
    _tree(tmp_path, {
        "shared/workers.py": _OAI_WORKERS,
        "app/main.py": _oai_main(
            'triage = Agent(name="triage", tools=[fetch], handoffs=[worker])',
            imports="from shared.workers import worker",
        ),
    })
    result = scan_path(tmp_path / "app" / "main.py")
    gap = _single_gap(result, "worker")
    assert Path(gap.file).name == "main.py"


NOT_AN_AGENT = {
    "factory call": (
        "\n\ndef make_worker():\n"
        '    return Agent(name="worker", tools=[run_shell])\n\n\n'
        "worker = make_worker()\n"
    ),
    "clone": '\n\nworker = base.clone(name="worker")\n',
}


@pytest.mark.parametrize("shape", sorted(NOT_AN_AGENT))
def test_importing_a_binding_that_is_not_a_recognized_agent_is_a_gap(tmp_path, shape):
    workers = _OAI_WORKERS.replace('worker = Agent(name="worker"', 'base = Agent(name="base"')
    if shape == "factory call":
        workers = _OAI_WORKERS.replace('worker = Agent(name="worker", tools=[run_shell])\n', "")
    result = scan_path(_tree(tmp_path, {
        "workers.py": workers + NOT_AN_AGENT[shape],
        "main.py": _oai_main('triage = Agent(name="triage", tools=[fetch], handoffs=[worker])'),
    }))
    gap = _single_gap(result, "worker")
    assert "workers.py:worker is not an agent the scanner recognizes" in gap.detail, gap.detail


def test_an_agent_in_skipped_test_code_is_a_gap(tmp_path):
    result = scan_path(_tree(tmp_path, {
        "tests/fake_agents.py": _OAI_WORKERS,
        "main.py": _oai_main(
            'triage = Agent(name="triage", tools=[fetch], handoffs=[worker])',
            imports="from tests.fake_agents import worker",
        ),
    }))
    _single_gap(result, "worker")


def test_an_agent_in_an_unparseable_file_is_a_gap(tmp_path):
    broken = _OAI_WORKERS.replace("tools=[run_shell])", "tools=[run_shell]")  # unclosed call
    result = scan_path(_tree(tmp_path, {
        "workers.py": broken,
        "main.py": _oai_main('triage = Agent(name="triage", tools=[fetch], handoffs=[worker])'),
    }))
    _single_gap(result, "worker")


# --------------------------------------------------------------------------- ids, shared nodes


def test_a_pulled_tool_colliding_with_a_local_one_is_suffixed_with_its_file(tmp_path):
    # main defines its own `run_shell` (a different definition); the worker's is pulled as
    # `run_shell@workers.py` (D36), and both stay analyzed.
    main = _oai_main(
        "@function_tool\n"
        "def run_shell(cmd: str) -> str:\n"
        '    return subprocess.run(["sh", "-c", cmd], capture_output=True, text=True).stdout\n'
        "\n\n"
        'triage = Agent(name="triage", tools=[fetch, run_shell], handoffs=[worker])',
        imports="import subprocess\n\nfrom workers import worker",
    )
    result = scan_path(_tree(tmp_path, {"workers.py": _OAI_WORKERS, "main.py": main}))
    paths = _paths(result)
    assert ("fetch", "triage", "worker", "run_shell@workers.py") in paths, paths
    assert ("fetch", "triage", "run_shell") in paths, paths
    assert _resolution_gaps(result) == []
    assert _gaps(result, "duplicate_node_name") == []


def _shared_tool_app(root: Path, approved: bool) -> Path:
    src = _SAFE / "imported_agents_shared_tool"
    files = {p.name: p.read_text(encoding="utf-8") for p in sorted(src.glob("*.py"))}
    if not approved:
        files["tools.py"] = files["tools.py"].replace("(needs_approval=True)", "")
    return _tree(root, files)


def test_a_shared_approved_tool_is_safe_from_both_sides():
    # Safe fixture: both agents use one approval-gated tools.py definition (D19).
    result = scan_path(_SAFE / "imported_agents_shared_tool")
    detail = [(f.rule_id, f.path or f.nodes_involved) for f in result.findings]
    assert result.findings == [], detail
    assert _resolution_gaps(result) == []


def test_a_shared_unapproved_tool_is_one_node_not_a_collision(tmp_path):
    # Control for the safe fixture: without the approval the same app is flagged, and the tool
    # both files resolve to one tools.py definition is merged, not suffixed.
    result = scan_path(_shared_tool_app(tmp_path, approved=False))
    paths = _paths(result)
    assert paths and all(p[-1] == "run_diagnostic" for p in paths), paths
    ids = {n for f in result.findings for n in [*f.path, *f.nodes_involved]}
    assert not [n for n in ids if "@" in n], ids
    assert _resolution_gaps(result) == []


def test_precondition_an_imported_approved_tool_keeps_its_approval(tmp_path):
    # No D35 involved: an agent using an approval-gated tool imported from another file. The
    # shared-tool safe fixture depends on this (the approval lives in tools.py's decorator).
    result = scan_path(_tree(tmp_path, {
        "tools.py": (_SAFE / "imported_agents_shared_tool" / "tools.py").read_text("utf-8"),
        "main.py": "from agents import Agent, WebSearchTool\n\nfrom tools import run_diagnostic\n\n"
                   'triage = Agent(name="triage", tools=[WebSearchTool(), run_diagnostic])\n',
    }))
    assert _paths(result) == [], _paths(result)


def test_the_defining_file_is_still_its_own_unit(tmp_path):
    # workers.py is an entry point too (no standalone skip, unlike a subgraph): its own source
    # reaches its own sink in its own unit, while main's unit sees main's source reach it as well.
    workers = _OAI_WORKERS.replace(
        'worker = Agent(name="worker", tools=[run_shell])',
        "import requests\n\n\n"
        "@function_tool\n"
        "def lookup(url: str) -> str:\n"
        "    return requests.get(url).text\n\n\n"
        'worker = Agent(name="worker", tools=[lookup, run_shell])',
    )
    result = scan_path(_tree(tmp_path, {
        "workers.py": workers,
        "main.py": _oai_main('triage = Agent(name="triage", tools=[fetch], handoffs=[worker])'),
    }))
    sinks = [(f.sink_id, f.sources) for f in result.findings if f.rule_id == "confused-deputy"]
    assert ("run_shell", ["lookup"]) in sinks, sinks  # workers.py's own unit
    assert any(sink == "run_shell" and "fetch" in sources for sink, sources in sinks), sinks
    assert _resolution_gaps(result) == []


# --------------------------------------------------------------------------- determinism


def test_output_is_identical_across_scans_and_hash_seeds(tmp_path):
    cycle = _tree(tmp_path, {
        "a.py": 'from agents import Agent\n\nfrom b import beta\n\n'
                'alpha = Agent(name="alpha", handoffs=[beta])\n',
        **_CYCLES["through a third file"],
    })
    for target in (_VULN / "imported_agents_openai", _VULN / "imported_agents_crewai", cycle):
        outputs = {_scan_cli(target, seed)[1] for seed in ("0", "1", "12345")}
        assert len(outputs) == 1, f"{target.name}: output differs across PYTHONHASHSEED values"
