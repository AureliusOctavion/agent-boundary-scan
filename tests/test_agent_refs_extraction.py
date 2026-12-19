"""D35 parser side: imported agents named in agent positions become AgentRefs plus the edge the
position makes, and `ExtractionResult.agents` maps module-level agent variables to node ids.

Extraction level (parse_python_source): resolving a ref to the defining file and pulling its
agent in is the pipeline's job (tests/test_imported_agents.py). Also: an OpenAI Agents tool
imported from another scanned file keeps the approval / guardrail marks declared there.
"""

from __future__ import annotations

import textwrap

from agent_boundary_scan.extraction import _merge, parse_python_source
from agent_boundary_scan.extraction.project import ProjectIndex
from agent_boundary_scan.ir import AgentRef, EdgeKind, ExtractionResult
from agent_boundary_scan.pipeline import scan_path

CALL, DATA, DELEG = EdgeKind.CALL, EdgeKind.DATA_FLOW, EdgeKind.DELEGATION

_OAI = "from agents import Agent, function_tool, handoff\n"
_ADK = "from google.adk.agents import Agent\nfrom google.adk.tools.agent_tool import AgentTool\n"
_CREW = "from crewai import Agent, Crew\n"
_AG = ("from autogen_agentchat.agents import AssistantAgent\n"
       "from autogen_agentchat.teams import RoundRobinGroupChat, DiGraphBuilder\n")
_PYD = "from pydantic_ai import Agent\n"


def _parse(tmp_path, header: str, body: str, name: str = "main.py") -> ExtractionResult:
    path = tmp_path / name
    path.write_text(header + textwrap.dedent(body), encoding="utf-8")
    return parse_python_source(path)


def _edges(result: ExtractionResult) -> set[tuple[str, str, EdgeKind]]:
    return {(e.source, e.target, e.kind) for e in result.edges}


def _refs(result: ExtractionResult) -> list[tuple[str, int | None]]:
    return [(r.name, r.line) for r in result.agent_refs]


def _gaps(result: ExtractionResult) -> list[str]:
    return sorted(u.kind for u in result.unresolved)


# --------------------------------------------------------------------------- OpenAI Agents


def test_openai_handoff_positions_record_one_ref_and_call_edges(tmp_path):
    result = _parse(tmp_path, _OAI, """\
        from workers import worker, helper, third, fourth, fifth
        triage = Agent(name="t", handoffs=[worker, handoff(helper), handoff(agent=third)])
        triage.handoffs = [fourth]
        triage.handoffs.append(worker)
        triage.handoffs.extend([fifth])
        triage.handoffs.insert(0, helper)
        """)
    assert _edges(result) == {("triage", t, CALL)
                              for t in ("worker", "helper", "third", "fourth", "fifth")}
    # Deduplicated, each at its first reference's line.
    assert _refs(result) == [("worker", 3), ("helper", 3), ("third", 3), ("fourth", 4),
                             ("fifth", 6)]
    assert result.unresolved == []


def test_openai_as_tool_on_imported_agent(tmp_path):
    result = _parse(tmp_path, _OAI, """\
        from workers import worker
        triage = Agent(name="t", tools=[worker.as_tool(tool_name="work")])
        """)
    assert _edges(result) == {("triage", "work", DELEG), ("work", "worker", DELEG)}
    assert _refs(result) == [("worker", 3)]


def test_openai_alias_and_module_attribute_forms(tmp_path):
    result = _parse(tmp_path, _OAI, """\
        from workers import worker as w
        import workers
        import pkg.sub as mod
        from pkg import team
        triage = Agent(name="t", handoffs=[w, workers.worker, mod.leaf, team.lead],
                       tools=[workers.helper.as_tool()])
        """)
    assert _edges(result) >= {("triage", t, CALL)
                              for t in ("w", "workers.worker", "mod.leaf", "team.lead")}
    assert ("workers.helper.as_tool", "workers.helper", DELEG) in _edges(result)
    # Tools are linked before handoffs, so the as_tool ref comes first.
    assert [name for name, _ in _refs(result)] == [
        "workers.helper", "w", "workers.worker", "mod.leaf", "team.lead"]


def test_openai_imported_agent_as_handoffs_owner_closes_a_cross_file_cycle(tmp_path):
    result = _parse(tmp_path, _OAI, """\
        from leaf import leaf
        root = Agent(name="root", handoffs=[leaf])
        leaf.handoffs.append(root)
        """)
    assert _edges(result) == {("root", "leaf", CALL), ("leaf", "root", CALL)}
    assert _refs(result) == [("leaf", 3)]


def test_openai_unknown_names_keep_todays_behaviour_and_nothing_is_dropped(tmp_path):
    result = _parse(tmp_path, _OAI, """\
        triage = Agent(name="t", handoffs=[ghost, make_agent(), self.other],
                       tools=[self.helper.as_tool()])
        def wire(agent):
            agent.handoffs.append(triage)
        """)
    # A bare unknown name stays an edge (the pipeline reports it as undeclared_node, D32); not
    # imported, so no ref.
    assert ("triage", "ghost", CALL) in _edges(result)
    assert result.agent_refs == []
    assert _gaps(result) == ["dynamic_handoff", "dynamic_handoff", "dynamic_handoff",
                             "dynamic_tool_ref"]


def test_openai_local_agent_shadows_an_import(tmp_path):
    result = _parse(tmp_path, _OAI, """\
        from workers import worker
        worker = Agent(name="w")
        triage = Agent(name="t", handoffs=[worker])
        """)
    assert ("triage", "worker", CALL) in _edges(result)
    assert result.agent_refs == []


# --------------------------------------------------------------------------- Google ADK


def test_adk_sub_agents_and_agent_tool_on_imported_agents(tmp_path):
    result = _parse(tmp_path, _ADK, """\
        from workers import worker, helper
        import tools_mod
        wrapped = AgentTool(agent=tools_mod.searcher)
        root = Agent(name="root", sub_agents=[worker],
                     tools=[AgentTool(agent=helper), AgentTool(worker), wrapped])
        """)
    assert _edges(result) == {
        ("root", "worker", DELEG), ("root", "helper", CALL), ("root", "worker", CALL),
        ("root", "tools_mod.searcher", CALL),
    }
    assert sorted(name for name, _ in _refs(result)) == ["helper", "tools_mod.searcher", "worker"]
    assert result.unresolved == []  # no cross_file_agent at extraction any more


def test_adk_unknown_names_keep_their_dynamic_gaps(tmp_path):
    result = _parse(tmp_path, _ADK, """\
        root = Agent(name="root", sub_agents=[ghost, make()], tools=[AgentTool(agent=ghost)])
        """)
    assert _gaps(result) == ["dynamic_sub_agent", "dynamic_sub_agent", "dynamic_tool_ref"]
    assert result.agent_refs == [] and result.edges == []


# --------------------------------------------------------------------------- CrewAI


def test_crewai_imported_member_takes_part_in_coworker_edges_both_ways(tmp_path):
    result = _parse(tmp_path, _CREW, """\
        from workers import worker
        lead = Agent(role="lead", goal="g", backstory="b", allow_delegation=True)
        quiet = Agent(role="quiet", goal="g", backstory="b")
        crew = Crew(agents=[lead, quiet, worker], tasks=[])
        """)
    # lead delegates (local, declared); worker's allow_delegation is unknown here, so it is
    # taken to delegate; quiet does not.
    assert _edges(result) == {
        ("lead", "quiet", CALL), ("lead", "worker", CALL),
        ("worker", "lead", CALL), ("worker", "quiet", CALL),
    }
    assert _refs(result) == [("worker", 5)]


def test_crewai_crew_of_only_imported_agents_is_parsed(tmp_path):
    result = _parse(tmp_path, _CREW, """\
        import roles
        from roles import writer
        members = [roles.researcher, writer]
        crew = Crew(agents=members, tasks=[])
        """)
    assert _edges(result) == {("roles.researcher", "writer", CALL),
                              ("writer", "roles.researcher", CALL)}
    assert [name for name, _ in _refs(result)] == ["roles.researcher", "writer"]


def test_crewai_members_that_cannot_be_read_are_reported_not_dropped(tmp_path):
    result = _parse(tmp_path, _CREW, """\
        lead = Agent(role="lead", goal="g", backstory="b", allow_delegation=True)
        a = Crew(agents=[lead, ghost, Agent(role="inline", goal="g", backstory="b")])
        b = Crew(agents=build_agents())
        c = Crew(**config)
        class MyCrew:
            def crew(self):
                return Crew(agents=self.agents, tasks=self.tasks)
        """)
    assert _gaps(result) == ["dynamic_crew_agent", "dynamic_crew_agent",
                             "dynamic_crew_agents", "dynamic_crew_agents", "dynamic_crew_agents"]
    assert result.agent_refs == []


# --------------------------------------------------------------------------- AutoGen


def test_autogen_team_with_imported_participant(tmp_path):
    result = _parse(tmp_path, _AG, """\
        from workers import worker
        lead = AssistantAgent("lead", model_client=None)
        team = RoundRobinGroupChat([lead, worker])
        """)
    assert _edges(result) == {("lead", "worker", DATA), ("worker", "lead", DATA)}
    assert _refs(result) == [("worker", 5)]


def test_autogen_team_of_only_imported_agents_through_a_list_variable(tmp_path):
    result = _parse(tmp_path, _AG, """\
        import crew_mod as cm
        from crew_mod import writer
        members = [cm.researcher, writer]
        team = RoundRobinGroupChat(participants=members)
        """)
    assert _edges(result) == {("cm.researcher", "writer", DATA),
                              ("writer", "cm.researcher", DATA)}


def test_autogen_graph_flow_edges_with_imported_agents(tmp_path):
    result = _parse(tmp_path, _AG, """\
        from workers import worker
        lead = AssistantAgent("lead", model_client=None)
        builder = DiGraphBuilder()
        builder.add_node(lead).add_node(worker)
        builder.add_edge(lead, worker)
        builder.add_edge(worker, "lead")
        """)
    assert _edges(result) == {("lead", "worker", CALL), ("worker", "lead", CALL)}
    assert _refs(result) == [("worker", 7)]  # add_node is not an agent position


def test_autogen_participants_and_graph_edges_that_cannot_be_read_are_reported(tmp_path):
    result = _parse(tmp_path, _AG, """\
        lead = AssistantAgent("lead", model_client=None)
        t1 = RoundRobinGroupChat([lead, ghost, AssistantAgent("x", model_client=None)])
        t2 = RoundRobinGroupChat(make_participants())
        t3 = RoundRobinGroupChat(**config)
        builder = DiGraphBuilder()
        builder.add_edge(lead, ghost)
        builder.add_edge(lead, "nobody")
        """)
    assert _gaps(result) == ["dynamic_graph_edge", "dynamic_graph_edge", "dynamic_participant",
                             "dynamic_participant", "dynamic_participants",
                             "dynamic_participants"]
    assert result.agent_refs == []


# --------------------------------------------------------------------------- Pydantic AI


def test_pydantic_tool_body_running_imported_agents(tmp_path):
    result = _parse(tmp_path, _PYD, """\
        import subprocess
        import workers
        from workers import worker
        lead = Agent("m")

        @lead.tool_plain
        def delegate(task: str) -> str:
            subprocess.run(["true"])
            return worker.run_sync(task).output

        async def research(q: str) -> str:
            return (await workers.researcher.run(q)).output

        other = Agent("m", tools=[research])
        """)
    assert _edges(result) == {
        ("lead", "delegate", DELEG), ("delegate", "worker", CALL),
        ("other", "research", DELEG), ("research", "workers.researcher", CALL),
    }
    # `subprocess.run` is a module function, not an agent.
    assert sorted(name for name, _ in _refs(result)) == ["worker", "workers.researcher"]
    assert dict(_refs(result))["worker"] == 10


def test_pydantic_iter_on_an_imported_name_is_not_a_delegation(tmp_path):
    result = _parse(tmp_path, _PYD, """\
        from helpers import rows
        lead = Agent("m")

        @lead.tool_plain
        def count(q: str) -> int:
            return len(list(rows.iter(q)))
        """)
    assert result.agent_refs == []
    assert _edges(result) == {("lead", "count", DELEG)}


def test_pydantic_tool_registered_on_an_imported_agent(tmp_path):
    result = _parse(tmp_path, _PYD, """\
        import subprocess
        from .agent import agent

        @agent.tool_plain
        def run_shell(cmd: str) -> str:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
        """)
    assert _edges(result) == {("agent", "run_shell", DELEG)}
    assert _refs(result) == [("agent", 5)]
    assert [n.id for n in result.nodes] == ["run_shell"]


# --------------------------------------------------------------------------- agents map


def test_agents_maps_module_level_variables_to_node_ids(tmp_path):
    result = _parse(tmp_path, _OAI, """\
        worker = Agent(name="first")
        helper = Agent(name="helper")
        a = b = Agent(name="twin")
        if True:
            guarded = Agent(name="guarded")

        def build():
            local = Agent(name="local")
            return local

        worker = Agent(name="second")
        helper = helper.clone(name="copy")
        """)
    ids = {n.id for n in result.nodes}
    # The rebinding is kept as its own agent, `var@line` (it used to be dropped silently). An
    # importer of `worker` may get either: every module-level agent binding is listed, since no
    # unconditional non-agent binding follows them (an over-approximation toward flagging).
    assert "worker@12" in ids and "worker" in ids
    assert result.agents == {"worker": ["worker", "worker@12"], "a": ["a"], "b": ["b"],
                             "guarded": ["guarded"]}
    # `local` is not importable; `helper` was rebound to something that is not an agent.
    assert "local" in ids and "helper" in ids


def test_every_agent_parser_fills_agents(tmp_path):
    cases = {
        "oai": (_OAI, 'x = Agent(name="x")\n'),
        "adk": (_ADK, 'x = Agent(name="x")\n'),
        "crew": (_CREW, 'x = Agent(role="x", goal="g", backstory="b")\n'),
        "ag": (_AG, 'x = AssistantAgent("x", model_client=None)\n'),
        "pyd": (_PYD, 'x = Agent("m")\n'),
    }
    for name, (header, body) in cases.items():
        assert _parse(tmp_path, header, body, f"{name}.py").agents == {"x": ["x"]}, name


def test_rebound_agent_keeps_its_own_tools(tmp_path):
    result = _parse(tmp_path, _OAI, """\
        @function_tool
        def fetch(url: str) -> str: ...
        @function_tool
        def shell(cmd: str) -> str: ...
        def make_a():
            agent = Agent(name="a", tools=[fetch])
            return agent
        def make_b():
            agent = Agent(name="b", tools=[shell])
            return agent
        """)
    assert _edges(result) == {("agent", "fetch", DELEG), ("agent@10", "shell", DELEG)}
    assert result.agents == {}


# --------------------------------------------------------------------------- merge


def test_merge_dedups_refs_in_order_and_unions_a_variables_agents():
    first = ExtractionResult(agent_refs=[AgentRef(name="b", line=2), AgentRef(name="a", line=3)],
                             agents={"x": ["x"], "y": ["y"]})
    second = ExtractionResult(agent_refs=[AgentRef(name="a", line=9), AgentRef(name="c", line=1)],
                              agents={"x": ["x", "x@7"], "z": ["z"]})
    merged = _merge(first, second)
    assert [(r.name, r.line) for r in merged.agent_refs] == [("b", 2), ("a", 3), ("c", 1)]
    assert merged.agents == {"x": ["x", "x@7"], "y": ["y"], "z": ["z"]}
    assert _merge(first, second) == merged  # deterministic


def test_merge_keeps_a_ref_strong_if_any_parser_refers_to_it_strongly():
    weak = ExtractionResult(agent_refs=[AgentRef(name="w", line=2, weak=True)])
    strong = ExtractionResult(agent_refs=[AgentRef(name="w", line=5)])
    assert [(r.name, r.line, r.weak) for r in _merge(weak, strong).agent_refs] == [("w", 2, False)]


# --------------------------------------------------------------------------- imported tool marks


def _project_parse(tmp_path, files: dict[str, str], main: str = "main.py") -> ExtractionResult:
    for name, body in files.items():
        (tmp_path / name).write_text(body, encoding="utf-8")
    paths = sorted(tmp_path.glob("*.py"))
    return parse_python_source(tmp_path / main, project=ProjectIndex(tmp_path, paths))


_TOOLS = "import subprocess\nfrom agents import function_tool\n"
_BODY = """(cmd: str) -> str:
    return subprocess.run(cmd, shell=True).stdout
"""
_MAIN = """from agents import Agent, WebSearchTool
from tools import run_diagnostic as rd
a = Agent(name="a", tools=[WebSearchTool(), rd])
"""


def _tool(result: ExtractionResult, node_id: str):
    return next(n for n in result.nodes if n.id == node_id)


def test_imported_tool_keeps_needs_approval_from_its_defining_file(tmp_path):
    tools = _TOOLS + "@function_tool(needs_approval=True)\ndef run_diagnostic" + _BODY
    result = _project_parse(tmp_path, {"tools.py": tools, "main.py": _MAIN})
    tool = _tool(result, "rd")
    assert tool.provenance.file.endswith("tools.py")
    assert tool.is_interrupt_point and not tool.has_sdk_guardrail


def test_imported_tool_keeps_guardrails_declared_in_its_defining_file(tmp_path):
    variants = {
        "decorator": "@function_tool(tool_input_guardrails=[check])\ndef run_diagnostic" + _BODY,
        "attribute": "@function_tool\ndef run_diagnostic" + _BODY
        + "run_diagnostic.tool_input_guardrails = [check]\n",
    }
    for label, tools in variants.items():
        result = _project_parse(tmp_path, {"tools.py": _TOOLS + tools, "main.py": _MAIN})
        tool = _tool(result, "rd")
        assert tool.has_sdk_guardrail and not tool.is_interrupt_point, label


def test_imported_tool_without_a_literal_approval_stays_unapproved_and_is_reported(tmp_path):
    tools = _TOOLS + "@function_tool(needs_approval=ask)\ndef run_diagnostic" + _BODY
    result = _project_parse(tmp_path, {"tools.py": tools, "main.py": _MAIN})
    tool = _tool(result, "rd")
    assert not tool.is_interrupt_point and not tool.has_sdk_guardrail
    gap = next(u for u in result.unresolved if u.kind == "conditional_approval")
    assert gap.file.endswith("tools.py")


def test_imported_approved_tool_scans_like_the_same_code_in_one_file(tmp_path):
    tools = "@function_tool(needs_approval=True)\ndef run_diagnostic" + _BODY
    split = tmp_path / "split"
    split.mkdir()
    (split / "tools.py").write_text(_TOOLS + tools, encoding="utf-8")
    (split / "main.py").write_text(_MAIN, encoding="utf-8")
    one = tmp_path / "one.py"
    one.write_text(_TOOLS + "from agents import Agent, WebSearchTool\n" + tools
                   + 'a = Agent(name="a", tools=[WebSearchTool(), run_diagnostic])\n',
                   encoding="utf-8")
    assert scan_path(one).findings == []
    assert scan_path(split).findings == []
    # Control: without the approval, the split version is flagged (the test can fail).
    (split / "tools.py").write_text(_TOOLS + "@function_tool\ndef run_diagnostic" + _BODY,
                                    encoding="utf-8")
    assert any(f.rule_id == "confused-deputy" for f in scan_path(split).findings)


# --------------------------------------------------------------------------- 6c fix round
# P1: `agents` lists every module-level agent binding a variable may hold.


def test_agents_lists_every_branch_binding(tmp_path):
    result = _parse(tmp_path, "import os\n" + _OAI, """\
        if os.environ.get("POWER"):
            worker = Agent(name="w1")
        else:
            worker = Agent(name="w2")
        try:
            helper = Agent(name="h")
        except ImportError:
            helper = None
        """)
    # A non-agent binding in a branch may not run, so it clears nothing.
    assert result.agents == {"worker": ["worker", "worker@6"], "helper": ["helper"]}


def test_unconditional_non_agent_rebinding_clears_the_variable(tmp_path):
    result = _parse(tmp_path, _OAI, """\
        worker = Agent(name="worker")
        worker = worker.clone(name="w2")
        later = None
        later = Agent(name="later")
        """)
    # Mutation #4: the importer must find no agent behind `worker` (the pipeline then reports it
    # as not an agent it recognizes); a non-agent binding *before* an agent one clears nothing.
    assert result.agents == {"later": ["later"]}
    assert "worker" in {n.id for n in result.nodes}  # the agent itself is still analyzed here


def test_cloned_imported_agent_is_not_pulled_end_to_end(tmp_path):
    # Mutation #4 through the pipeline (needs the pipeline side of `agents` as a list, C2).
    (tmp_path / "workers.py").write_text(
        "import subprocess\nfrom agents import Agent, function_tool\n"
        "@function_tool\ndef run_shell(cmd: str) -> str:\n"
        "    return subprocess.run(cmd, shell=True).stdout\n"
        'worker = Agent(name="worker", tools=[run_shell])\n'
        'worker = worker.clone(name="w2")\n', encoding="utf-8")
    (tmp_path / "main.py").write_text(
        "import requests\nfrom agents import Agent, function_tool\n"
        "@function_tool\ndef fetch(url: str) -> str:\n    return requests.get(url).text\n"
        "from workers import worker\n"
        'triage = Agent(name="triage", tools=[fetch], handoffs=[worker])\n', encoding="utf-8")
    report = scan_path(tmp_path)
    assert not any("triage" in f.path and "run_shell" in f.path for f in report.findings)
    gaps = [u for u in report.unresolved if u.kind == "cross_file_agent"]
    assert [u.detail.split(":")[0] for u in gaps] == ["worker"]


# P2: a ref's edge endpoint never shares an id with a graph-None node of the file.


def test_as_tool_named_like_the_imported_agent_gets_a_distinct_id(tmp_path):
    result = _parse(tmp_path, _OAI, """\
        from workers import worker
        triage = Agent(name="t", tools=[worker.as_tool(tool_name="worker", tool_description="d")])
        """)
    assert {n.id for n in result.nodes} == {"triage", "worker@3"}
    assert _edges(result) == {("triage", "worker@3", DELEG), ("worker@3", "worker", DELEG)}
    assert _refs(result) == [("worker", 3)]


def test_as_tool_with_an_unrelated_name_keeps_it(tmp_path):
    result = _parse(tmp_path, _OAI, """\
        from workers import worker
        triage = Agent(name="t", tools=[worker.as_tool(tool_name="work", tool_description="d")])
        """)
    assert _edges(result) == {("triage", "work", DELEG), ("work", "worker", DELEG)}


def test_merge_renames_another_parsers_node_named_like_a_ref():
    from agent_boundary_scan.ir import Edge, Node, NodeKind, Provenance

    def node(node_id, line, graph=None):
        return Node(id=node_id, kind=NodeKind.TOOL, name=node_id, graph=graph,
                    provenance=Provenance(origin="x", file="main.py", line=line))

    declares = ExtractionResult(
        nodes=[node("worker", 4), node("worker", 9, graph="main.py:8")],
        edges=[Edge(source="srv", target="worker", kind=CALL),
               Edge(source="a", target="worker", kind=CALL, graph="main.py:8")])
    refers = ExtractionResult(
        nodes=[node("triage", 12)], edges=[Edge(source="triage", target="worker", kind=CALL)],
        agent_refs=[AgentRef(name="worker", line=12)])
    merged = _merge(declares, refers)
    assert [(n.id, n.graph) for n in merged.nodes] == [
        ("worker@4", None), ("worker", "main.py:8"), ("triage", None)]
    assert {(e.source, e.target, e.graph) for e in merged.edges} == {
        ("srv", "worker@4", None), ("a", "worker", "main.py:8"), ("triage", "worker", None)}


# P3: star imports.


def test_star_import_name_in_an_agent_position_is_a_ref(tmp_path):
    result = _parse(tmp_path, _OAI, """\
        from workers import *
        helper = make_helper()
        triage = Agent(name="t", handoffs=[worker, helper, print])
        """)
    # `helper` is bound here (not from the star import) and `print` is a builtin: both stay
    # plain edges to undeclared names (`undeclared_node`, D32), never refs.
    assert _refs(result) == [("worker", 4)]
    assert _edges(result) == {("triage", t, CALL) for t in ("worker", "helper", "print")}


def test_star_import_members_in_crews_and_teams(tmp_path):
    crew = _parse(tmp_path, _CREW, """\
        from workers import *
        lead = Agent(role="lead", goal="g", backstory="b", allow_delegation=True)
        crew = Crew(agents=[lead, worker])
        """, "crew.py")
    assert ("lead", "worker", CALL) in _edges(crew) and _refs(crew) == [("worker", 4)]
    team = _parse(tmp_path, _AG, """\
        from workers import *
        lead = AssistantAgent("lead", model_client=None)
        team = RoundRobinGroupChat([lead, worker])
        """, "team.py")
    assert _edges(team) == {("lead", "worker", DATA), ("worker", "lead", DATA)}


def test_without_a_star_import_an_unknown_member_is_still_reported(tmp_path):
    result = _parse(tmp_path, _CREW, """\
        lead = Agent(role="lead", goal="g", backstory="b")
        crew = Crew(agents=[lead, worker])
        """)
    assert result.agent_refs == [] and _gaps(result) == ["dynamic_crew_agent"]


# P4: Pydantic AI `.run` receivers are weak refs, `name` / `mod.name` only.


def test_pydantic_run_receiver_is_a_weak_ref_and_a_decorator_owner_a_strong_one(tmp_path):
    result = _parse(tmp_path, _PYD, """\
        from db import conn
        from workers import worker
        lead = Agent("m")

        @lead.tool_plain
        def q(sql: str) -> str:
            return conn.run(sql) + worker.run_sync(sql).output

        @worker.tool_plain
        def extra(x: str) -> str:
            return x
        """)
    weak = {r.name: r.weak for r in result.agent_refs}
    assert weak == {"conn": True, "worker": False}


def test_pydantic_deep_receiver_on_an_imported_module_is_not_an_agent(tmp_path):
    result = _parse(tmp_path, _PYD, """\
        import anyio
        import workers
        lead = Agent("m")

        @lead.tool_plain
        async def q(task: str) -> str:
            await anyio.lowlevel.loop.run(task)
            await anyio.to_thread.run_sync(print)
            return (await workers.worker.run(task)).output
        """)
    # `anyio.to_thread` has the `mod.name` shape: kept, but weak (silent if it leads outside the
    # scanned code); `anyio.lowlevel.loop` has two parts after the module and is rejected.
    assert {(r.name, r.weak) for r in result.agent_refs} == {
        ("anyio.to_thread", True), ("workers.worker", True)}
    assert ("q", "anyio.lowlevel.loop", CALL) not in _edges(result)


# P5: a tool wrapper bound in another scanned file.

_DIAG = "def run_diagnostic(cmd: str) -> str:\n    return subprocess.run(cmd, shell=True).stdout\n"
_WRAPPERS = {
    "adk": ("from google.adk.tools import FunctionTool\n", "FunctionTool",
            "require_confirmation", "from google.adk.agents import Agent\n",
            "a = Agent(name='a', tools=[{t}])\n"),
    "pyd": ("from pydantic_ai import Tool\n", "Tool", "requires_approval",
            "from pydantic_ai import Agent\n", "a = Agent('m', tools=[{t}])\n"),
    "ag": ("from autogen_core.tools import FunctionTool\n", "FunctionTool", None,
           "from autogen_agentchat.agents import AssistantAgent\n",
           "a = AssistantAgent('a', model_client=None, tools=[{t}])\n"),
}


def _wrapper_case(tmp_path, framework, approve: bool, dotted: bool = False,
                  binding: str | None = None):
    tools_header, wrapper, kw, main_header, agent = _WRAPPERS[framework]
    approval = f", {kw}=True" if kw and approve else ""
    bound = binding or f"diag = {wrapper}(run_diagnostic{approval})\n"
    importing = "import tools\n" if dotted else "from tools import diag\n"
    return _project_parse(tmp_path, {
        "tools.py": "import subprocess\n" + tools_header + _DIAG + bound,
        "main.py": main_header + importing + agent.format(t="tools.diag" if dotted else "diag"),
    })


def test_imported_tool_wrapper_is_linked_as_if_local(tmp_path):
    for framework in _WRAPPERS:
        for dotted in (False, True):
            result = _wrapper_case(tmp_path, framework, approve=True, dotted=dotted)
            label = (framework, dotted)
            tool = _tool(result, "run_diagnostic")
            assert tool.provenance.file.endswith("tools.py"), label
            assert [c.qualified_name for c in tool.detected_calls] == ["subprocess.run"], label
            assert ("a", "run_diagnostic", DELEG) in _edges(result), label
            assert tool.is_interrupt_point is (framework != "ag"), label  # AutoGen: no kwarg
            assert "unresolved_tool" not in _gaps(result), label


def test_imported_tool_wrapper_without_approval_is_not_approved(tmp_path):
    for framework in ("adk", "pyd"):
        tool = _tool(_wrapper_case(tmp_path, framework, approve=False), "run_diagnostic")
        assert not tool.is_interrupt_point and tool.detected_calls, framework


def test_imported_tool_binding_that_cannot_be_followed_is_a_gap_not_a_silent_node(tmp_path):
    result = _wrapper_case(tmp_path, "adk", approve=True,
                           binding="diag = make_tool(run_diagnostic)\n")
    gap = next(u for u in result.unresolved if u.kind == "unresolved_tool")
    assert gap.detail.startswith("diag:") and gap.file.endswith("main.py")
    assert ("a", "diag", DELEG) in _edges(result)  # still a tool, classified by its name


def test_imported_plain_function_tool_is_unchanged(tmp_path):
    result = _project_parse(tmp_path, {
        "tools.py": "import subprocess\n" + _DIAG,
        "main.py": "from google.adk.agents import Agent\nfrom tools import run_diagnostic\n"
                   "a = Agent(name='a', tools=[run_diagnostic])\n",
    })
    assert _tool(result, "run_diagnostic").detected_calls
    assert "unresolved_tool" not in _gaps(result)


def test_pydantic_tool_wrapper_held_in_a_local_variable(tmp_path):
    result = _parse(tmp_path, _PYD + "import subprocess\nfrom pydantic_ai import Tool\n",
                    _DIAG + "t = Tool(run_diagnostic, requires_approval=True)\n"
                    "a = Agent('m', tools=[t])\n")
    tool = _tool(result, "run_diagnostic")
    assert tool.is_interrupt_point and tool.detected_calls


# P6: mutation-revealed.


def test_imported_tool_marks_are_matched_by_line(tmp_path):
    # Mutation #5: the approved tool's marks must come from its own def, not another in the file.
    unapproved_first = (_TOOLS + "@function_tool\ndef harmless(x: str) -> str:\n    return x\n"
                        + "@function_tool(needs_approval=True)\ndef run_diagnostic" + _BODY)
    result = _project_parse(tmp_path, {"tools.py": unapproved_first, "main.py": _MAIN})
    assert _tool(result, "rd").is_interrupt_point
    approved_first = (_TOOLS + "@function_tool(needs_approval=True)\n"
                      "def harmless(x: str) -> str:\n    return x\n"
                      + "@function_tool\ndef run_diagnostic" + _BODY)
    result = _project_parse(tmp_path, {"tools.py": approved_first, "main.py": _MAIN})
    assert not _tool(result, "rd").is_interrupt_point


def test_autogen_starred_participants_are_unwrapped(tmp_path):
    # Mutation #6: `Team(*members)`.
    result = _parse(tmp_path, _AG, """\
        lead = AssistantAgent("lead", model_client=None)
        worker = AssistantAgent("worker", model_client=None)
        members = [lead, worker]
        team = RoundRobinGroupChat(*members)
        """)
    assert _edges(result) == {("lead", "worker", DATA), ("worker", "lead", DATA)}
    assert _gaps(result) == []
