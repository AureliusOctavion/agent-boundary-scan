"""Phase 6c core: imported agents (D35) pulled into the graph that names them.

`ProjectIndex.resolve_binding` is tested on real files. Pipeline tests write the source files (the
import tables `resolve_binding` reads) but build each file's ExtractionResult by hand, with the
`agent_refs` and `agents` the parsers are specified to emit, and call `_graph_units`, so each
pull rule (resolution, content, merge, D36 collision, recursion, cycles, failures, on-demand fetch,
determinism) is checked apart from any parser. The end-to-end tests at the bottom go through
`scan_path` and need the parser side of D35 too.
"""

import random
import textwrap
from pathlib import Path

from agent_boundary_scan.config import Config
from agent_boundary_scan.ir import (
    AgentRef,
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
    Unresolved,
)
from agent_boundary_scan.pipeline import _graph_units, _OnDemand, _project_index, scan_path

CALL, DELEGATION, DATA_FLOW = EdgeKind.CALL, EdgeKind.DELEGATION, EdgeKind.DATA_FLOW
W = "worker = Agent(name='w')\n"  # workers.py binds `worker`


def _write(root: Path, files: dict[str, str]) -> None:
    for name, source in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source))


def _node(node_id: str, file: Path, line: int, kind: NodeKind = NodeKind.AGENT, **extra) -> Node:
    return Node(id=node_id, kind=kind, name=node_id,
                provenance=Provenance(origin="openai_agents", file=str(file), line=line), **extra)


def _tool(node_id: str, file: Path, line: int, **extra) -> Node:
    return _node(node_id, file, line, NodeKind.TOOL, **extra)


def _edge(source: str, target: str, kind: EdgeKind = CALL) -> Edge:
    return Edge(source=source, target=target, kind=kind)


def _units(root: Path, *extractions: tuple[Path, ExtractionResult], fetch=None):
    gaps: list[Unresolved] = []
    units = _graph_units([(str(p), e) for p, e in extractions], gaps, root, fetch,
                         project=_project_index(root))
    return units, gaps


def _edges(unit: ExtractionResult) -> set[tuple[str, str, EdgeKind]]:
    return {(e.source, e.target, e.kind) for e in unit.edges}


def _unit_with(units, node_id: str) -> ExtractionResult:
    return next(u for u in units if node_id in {n.id for n in u.nodes})


def _ids(unit: ExtractionResult) -> set[str]:
    return {n.id for n in unit.nodes}


def _main(root: Path, ref: str = "worker", line: int = 1, extra_nodes=(), extra_edges=()):
    """main.py: `lead` with a `fetch` tool, handing off to the imported agent `ref`."""
    main = root / "main.py"
    return main, ExtractionResult(
        nodes=[_node("lead", main, 5), _tool("fetch", main, 3), *extra_nodes],
        edges=[_edge("lead", "fetch", DELEGATION), _edge("lead", ref), *extra_edges],
        agent_refs=[AgentRef(name=ref, line=line)],
        agents={"lead": ["lead"]},
    )


def _workers(root: Path, name: str = "workers.py", agent: str = "worker", tool_line: int = 3,
             extra_nodes=(), extra_edges=(), refs=(), **tool_extra):
    """workers.py: `worker` with a `run_shell` tool."""
    path = root / name
    return path, ExtractionResult(
        nodes=[_node(agent, path, 8), _tool("run_shell", path, tool_line, **tool_extra),
               *extra_nodes],
        edges=[_edge(agent, "run_shell", DELEGATION), *extra_edges],
        agent_refs=list(refs),
        agents={agent: [agent]},
    )


def _gaps_of(gaps, kind: str) -> list[Unresolved]:
    return [g for g in gaps if g.kind == kind]


# --------------------------------------------------------------------------- resolve_binding


def _binding(root: Path, importer: str, name: str):
    project = _project_index(root)
    sym = project.symbols(root / importer)
    found = project.resolve_binding(sym, name)
    shown = None if found is None else (found[0].relative_to(root).as_posix(), found[1])
    return shown, [(g.kind, g.detail) for g in project.gaps]


def test_resolve_binding_follows_plain_alias_and_module_imports(tmp_path):
    _write(tmp_path, {
        "workers.py": "worker = Agent(name='w')\n",
        "main.py": """\
            from workers import worker
            from workers import worker as w
            import workers
            import workers as wk
        """,
    })
    for name in ("worker", "w", "workers.worker", "wk.worker"):
        assert _binding(tmp_path, "main.py", name) == (("workers.py", "worker"), [])


def test_resolve_binding_follows_a_submodule_imported_from_a_package(tmp_path):
    _write(tmp_path, {
        "pkg/__init__.py": "",
        "pkg/workers.py": "worker = Agent(name='w')\n",
        "main.py": "from pkg import workers\nimport pkg\n",
    })
    expected = (("pkg/workers.py", "worker"), [])
    assert _binding(tmp_path, "main.py", "workers.worker") == expected
    assert _binding(tmp_path, "main.py", "pkg.workers.worker") == expected


def test_resolve_binding_handles_a_namespace_package(tmp_path):
    _write(tmp_path, {
        "ns/workers.py": "worker = Agent(name='w')\n",  # no __init__.py
        "main.py": "import ns.workers\n",
    })
    assert _binding(tmp_path, "main.py", "ns.workers.worker") == (("ns/workers.py", "worker"), [])


def test_resolve_binding_follows_a_re_export_chain_and_star_imports(tmp_path):
    _write(tmp_path, {
        "pkg/__init__.py": "from .mid import worker\nfrom .starred import *\n",
        "pkg/mid.py": "from .deep import worker\n",
        "pkg/deep.py": "worker = Agent(name='w')\n",
        "pkg/starred.py": "from .leaf import *\n",
        "pkg/leaf.py": "other = Agent(name='o')\n",
        "main.py": "from pkg import worker, other\n",
    })
    assert _binding(tmp_path, "main.py", "worker") == (("pkg/deep.py", "worker"), [])
    assert _binding(tmp_path, "main.py", "other") == (("pkg/leaf.py", "other"), [])


def test_resolve_binding_prefers_the_import_over_a_fallback_assignment(tmp_path):
    _write(tmp_path, {
        "workers.py": "worker = Agent(name='w')\n",
        "main.py": """\
            try:
                from workers import worker
            except ImportError:
                worker = None
        """,
    })
    assert _binding(tmp_path, "main.py", "worker") == (("workers.py", "worker"), [])


def test_resolve_binding_returns_an_imported_objects_attribute(tmp_path):
    _write(tmp_path, {"m.py": "ns = make()\n", "main.py": "from m import ns\n"})
    assert _binding(tmp_path, "main.py", "ns.worker") == (("m.py", "ns.worker"), [])


def test_resolve_binding_re_export_cycle_is_unresolved(tmp_path):
    _write(tmp_path, {
        "a.py": "from b import worker\n",
        "b.py": "from a import worker\n",
        "main.py": "from a import worker\n",
    })
    found, gaps = _binding(tmp_path, "main.py", "worker")
    assert found is None
    assert [kind for kind, _ in gaps] == ["unresolved_import"]


def test_resolve_binding_chain_longer_than_the_hop_limit_is_unresolved(tmp_path):
    files = {f"m{i}.py": f"from m{i + 1} import worker\n" for i in range(7)}
    files["m7.py"] = "worker = Agent(name='w')\n"
    _write(tmp_path, {**files, "main.py": "from m0 import worker\n"})
    found, gaps = _binding(tmp_path, "main.py", "worker")
    assert found is None
    assert [kind for kind, _ in gaps] == ["unresolved_import"]


def test_resolve_binding_missing_name_and_ambiguous_module_are_gaps(tmp_path):
    _write(tmp_path, {
        "workers.py": "worker = Agent(name='w')\n",
        "x/dup.py": "worker = 1\n",
        "y/dup.py": "worker = 2\n",
        "main.py": "from workers import nobody\nfrom dup import worker\n",
    })
    assert _binding(tmp_path, "main.py", "nobody") == (
        None, [("unresolved_import", "workers.nobody")])
    assert _binding(tmp_path, "main.py", "worker") == (None, [("ambiguous_import", "dup")])


def test_resolve_binding_outside_the_project_is_silent(tmp_path):
    _write(tmp_path, {"main.py": "from agents_lib import worker\nimport other_lib\n"})
    assert _binding(tmp_path, "main.py", "worker") == (None, [])
    assert _binding(tmp_path, "main.py", "other_lib.worker") == (None, [])


# --------------------------------------------------------------------------- pulling


def test_imported_agent_is_pulled_with_its_tools(tmp_path):
    _write(tmp_path, {"main.py": "from workers import worker\n", "workers.py": W})
    main, workers = _main(tmp_path), _workers(tmp_path)
    units, gaps = _units(tmp_path, main, workers)

    assert gaps == []
    assert len(units) == 2  # the defining file is still analyzed on its own
    unit = _unit_with(units, "lead")
    assert _ids(unit) == {"lead", "fetch", "worker", "run_shell"}
    assert _edges(unit) == {
        ("lead", "fetch", DELEGATION), ("lead", "worker", CALL),
        ("worker", "run_shell", DELEGATION),
    }
    assert [_ids(u) for u in units if u is not unit] == [{"worker", "run_shell"}]


def test_alias_and_module_attribute_references_are_retargeted(tmp_path):
    for source, ref in (("from workers import worker as w\n", "w"),
                        ("import workers\n", "workers.worker"),
                        ("import workers as wk\n", "wk.worker")):
        _write(tmp_path, {"main.py": source, "workers.py": W})
        units, gaps = _units(tmp_path, _main(tmp_path, ref=ref), _workers(tmp_path))
        assert gaps == [], ref
        unit = _unit_with(units, "lead")
        assert ("lead", "worker", CALL) in _edges(unit), ref
        assert ref not in _ids(unit) | {e.target for e in unit.edges}, ref


def test_imported_team_member_edges_to_the_others_are_pulled(tmp_path):
    """A pulled agent's content includes the edges its own file's references take part in (an
    imported member of a team in the defining file), retargeted the same way."""
    _write(tmp_path, {
        "main.py": "from team import member\n",
        "team.py": "from helpers import helper\nmember = Agent()\n",
        "helpers.py": "helper = Agent()\n",
    })
    main = _main(tmp_path, ref="member")
    team = tmp_path / "team.py"
    team_x = ExtractionResult(
        nodes=[_node("member", team, 4)],
        edges=[_edge("member", "helper", DATA_FLOW), _edge("helper", "member", DATA_FLOW)],
        agent_refs=[AgentRef(name="helper", line=1)],
        agents={"member": ["member"]},
    )
    helpers = _workers(tmp_path, name="helpers.py", agent="helper")
    units, gaps = _units(tmp_path, main, (team, team_x), helpers)
    assert gaps == []
    unit = _unit_with(units, "lead")
    assert {("member", "helper", DATA_FLOW), ("helper", "member", DATA_FLOW),
            ("helper", "run_shell", DELEGATION)} <= _edges(unit)


def _chain(tmp_path: Path, length: int):
    """main -> a1 -> a2 -> ... -> a<length>: file f<i>.py defines a<i>, a<i> hands off to a<i+1>."""
    files = {"main.py": "from f1 import a1\n"}
    extractions = [_main(tmp_path, ref="a1")]
    for i in range(1, length + 1):
        path = tmp_path / f"f{i}.py"
        last = i == length
        imports = "" if last else f"from f{i + 1} import a{i + 1}\n"
        files[path.name] = imports + f"a{i} = Agent()\n"
        extractions.append((path, ExtractionResult(
            nodes=[_node(f"a{i}", path, 3), _tool(f"t{i}", path, 2)],
            edges=[_edge(f"a{i}", f"t{i}", DELEGATION),
                   *([] if last else [_edge(f"a{i}", f"a{i + 1}")])],
            agent_refs=[] if last else [AgentRef(name=f"a{i + 1}", line=1)],
            agents={f"a{i}": [f"a{i}"]},
        )))
    _write(tmp_path, files)
    return extractions


def test_recursion_reaches_five_pulls_deep(tmp_path):
    units, gaps = _units(tmp_path, *_chain(tmp_path, 5))
    assert gaps == []
    unit = _unit_with(units, "lead")
    assert {f"a{i}" for i in range(1, 6)} <= _ids(unit)
    assert ("a4", "a5", CALL) in _edges(unit)


def test_recursion_deeper_than_five_is_one_gap_and_drops_the_edge(tmp_path):
    units, gaps = _units(tmp_path, *_chain(tmp_path, 7))
    unit = _unit_with(units, "lead")
    assert {f"a{i}" for i in range(1, 6)} <= _ids(unit)
    assert "a6" not in _ids(unit)
    assert not any(e.target == "a6" for e in unit.edges)  # dangling edge dropped
    deeper = _gaps_of(gaps, "cross_file_agent")
    # main's unit stops at a5's reference to a6; f1's unit stops at a6's reference to a7.
    assert sorted((Path(g.file).name, g.line, g.detail) for g in deeper) == [
        ("f5.py", 1, "a6: imported agents nested deeper than 5"),
        ("f6.py", 1, "a7: imported agents nested deeper than 5"),
    ]
    assert _gaps_of(gaps, "undeclared_node") == []


def test_cross_file_cycle_is_wired_to_the_existing_copy(tmp_path):
    _write(tmp_path, {"main.py": "from workers import worker\nlead = Agent()\n",
                      "workers.py": "from main import lead\n" + W})
    main = _main(tmp_path)
    workers = _workers(tmp_path, extra_edges=[_edge("worker", "lead")],
                       refs=[AgentRef(name="lead", line=1)])
    units, gaps = _units(tmp_path, main, workers)
    assert gaps == []
    for unit in units:  # each file's unit holds the whole cycle, each agent once
        assert _ids(unit) == {"lead", "fetch", "worker", "run_shell"}
        assert {("lead", "worker", CALL), ("worker", "lead", CALL)} <= _edges(unit)
        assert len(unit.edges) == len(_edges(unit))  # no edge copied twice


def test_cycle_closing_at_the_depth_limit_is_wired_not_cut(tmp_path):
    """a5, pulled 5 deep, hands back to a1: a1 is already in the unit, so the reference is wired
    to it, never counted as a sixth pull."""
    extractions = _chain(tmp_path, 5)
    f5, last = extractions[-1]
    last.edges.append(_edge("a5", "a1"))
    last.agent_refs.append(AgentRef(name="a1", line=1))
    (tmp_path / "f5.py").write_text("from f1 import a1\na5 = Agent()\n")
    units, gaps = _units(tmp_path, *extractions)
    assert gaps == []
    unit = _unit_with(units, "lead")
    assert ("a5", "a1", CALL) in _edges(unit)
    assert not any(i.startswith("a1@") for i in _ids(unit))


def test_same_definition_is_merged_with_boundary_flags_anded(tmp_path):
    _write(tmp_path, {"main.py": "from workers import worker\n", "workers.py": W})
    tools = tmp_path / "tools.py"
    shared_main = _tool("run_shell", tools, 6, is_interrupt_point=True, has_rejection=True,
                        has_allowlist_check=True, has_sdk_guardrail=True,
                        confirmed_by_input=True)
    shared_worker = _tool("run_shell", tools, 6, is_interrupt_point=False, has_rejection=True,
                          has_allowlist_check=False, has_sdk_guardrail=True,
                          confirmed_by_input=False, wiring_inferred=True)
    main = _main(tmp_path, extra_nodes=[shared_main],
                 extra_edges=[_edge("lead", "run_shell", DELEGATION)])
    workers_path = tmp_path / "workers.py"
    workers = (workers_path, ExtractionResult(
        nodes=[_node("worker", workers_path, 8), shared_worker],
        edges=[_edge("worker", "run_shell", DELEGATION)], agents={"worker": ["worker"]},
    ))
    units, gaps = _units(tmp_path, main, workers)
    assert gaps == []
    unit = _unit_with(units, "lead")
    merged = [n for n in unit.nodes if n.name == "run_shell"]
    assert len(merged) == 1 and merged[0].id == "run_shell"
    flags = merged[0]
    assert (flags.is_interrupt_point, flags.has_rejection, flags.has_allowlist_check,
            flags.has_sdk_guardrail, flags.confirmed_by_input, flags.wiring_inferred) == (
        False, True, False, True, False, True)
    assert shared_main.is_interrupt_point and not shared_main.wiring_inferred  # input untouched


def test_collision_with_a_different_node_gets_the_file_suffix(tmp_path):
    _write(tmp_path, {"main.py": "from workers import worker\n", "workers.py": W})
    own = _tool("run_shell", tmp_path / "main.py", 4)
    main = _main(tmp_path, extra_nodes=[own], extra_edges=[_edge("lead", "run_shell", DELEGATION)])
    units, gaps = _units(tmp_path, main, _workers(tmp_path))
    assert gaps == []
    unit = _unit_with(units, "lead")
    assert {"run_shell", "run_shell@workers.py"} <= _ids(unit)
    assert ("worker", "run_shell@workers.py", DELEGATION) in _edges(unit)
    assert ("worker", "run_shell", DELEGATION) not in _edges(unit)
    pulled = next(n for n in unit.nodes if n.id == "run_shell@workers.py")
    assert pulled.name == "run_shell"


def test_second_collision_is_duplicate_node_name_and_never_miswired(tmp_path):
    _write(tmp_path, {"main.py": "from workers import worker\n", "workers.py": W})
    main_path = tmp_path / "main.py"
    main = _main(tmp_path, extra_nodes=[_tool("run_shell", main_path, 4),
                                        _tool("run_shell@workers.py", main_path, 6)])
    units, gaps = _units(tmp_path, main, _workers(tmp_path))
    assert [(g.kind, g.detail) for g in gaps] == [("duplicate_node_name", "run_shell@workers.py")]
    unit = _unit_with(units, "lead")
    assert not any(e.source == "worker" and e.target.startswith("run_shell") for e in unit.edges)


# --------------------------------------------------------------------------- failures


def _assert_one_gap(gaps, unit, ref: str, kind: str, detail: str | None = None):
    matching = [g for g in gaps if g.kind == kind]
    assert len(matching) == 1, gaps
    assert Path(matching[0].file).name == "main.py" and matching[0].line == 1
    if detail is not None:
        assert matching[0].detail == detail
    assert not [g for g in gaps if g.kind == "undeclared_node"]
    if kind != "cross_file_agent":
        assert not [g for g in gaps if g.kind == "cross_file_agent"]
    assert not any(ref in (e.source, e.target) for e in unit.edges)  # dangling edges dropped


def test_failure_module_outside_the_scan(tmp_path):
    _write(tmp_path, {"main.py": "from agents_lib import worker\n"})
    main = _main(tmp_path, extra_edges=[_edge("worker", "lead")])
    units, gaps = _units(tmp_path, main)
    _assert_one_gap(gaps, units[0], "worker", "cross_file_agent",
                    "worker: defined outside the scanned code")


def test_failure_binding_that_is_not_an_agent(tmp_path):
    _write(tmp_path, {"main.py": "from workers import worker\n",
                      "workers.py": "worker = make_worker()\n"})
    workers_path = tmp_path / "workers.py"
    units, gaps = _units(tmp_path, _main(tmp_path), (workers_path, ExtractionResult()))
    _assert_one_gap(gaps, _unit_with(units, "lead"), "worker", "cross_file_agent",
                    "worker: workers.py:worker is not an agent the scanner recognizes")


def test_failure_defining_file_not_extractable(tmp_path):
    _write(tmp_path, {"main.py": "from workers import worker\n",
                      "workers.py": "worker = Agent()\n"})
    units, gaps = _units(tmp_path, _main(tmp_path), fetch=lambda file: None)
    _assert_one_gap(gaps, units[0], "worker", "cross_file_agent",
                    "worker: workers.py is not analyzed (skipped test code, or not parseable)")


def test_failure_unresolved_and_ambiguous_imports_are_the_refs_gap(tmp_path):
    _write(tmp_path, {"main.py": "from workers import nobody\n", "workers.py": "x = 1\n"})
    units, gaps = _units(tmp_path, _main(tmp_path, ref="nobody"))
    _assert_one_gap(gaps, units[0], "nobody", "unresolved_import")

    _write(tmp_path, {"main.py": "from dup import worker\n", "x/dup.py": "", "y/dup.py": ""})
    units, gaps = _units(tmp_path, _main(tmp_path))
    _assert_one_gap(gaps, units[0], "worker", "ambiguous_import")


def test_failure_reported_once_for_a_ref_named_by_several_edges_and_units(tmp_path):
    _write(tmp_path, {"main.py": "from agents_lib import worker\nlead = Agent()\n",
                      "boss.py": "from main import lead\n"})
    main_path, boss_path = tmp_path / "main.py", tmp_path / "boss.py"
    main = (main_path, ExtractionResult(
        nodes=[_node("lead", main_path, 5)],
        edges=[_edge("lead", "worker"), _edge("worker", "lead")],
        agent_refs=[AgentRef(name="worker", line=1)],
        agents={"lead": ["lead"]},
    ))
    # boss.py pulls `lead`, whose edges name main.py's failing `worker` in a second unit.
    boss = (boss_path, ExtractionResult(
        nodes=[_node("boss", boss_path, 3)], edges=[_edge("boss", "lead")],
        agent_refs=[AgentRef(name="lead", line=1)], agents={"boss": ["boss"]},
    ))
    units, gaps = _units(tmp_path, main, boss)
    assert len(units) == 2
    assert ("boss", "lead", CALL) in _edges(_unit_with(units, "boss"))
    assert len(_gaps_of(gaps, "cross_file_agent")) == 1
    assert _gaps_of(gaps, "undeclared_node") == []


def test_builder_edge_naming_a_ref_is_a_builder_node_not_the_import(tmp_path):
    """C1: `add_edge("g", "worker")` names a node of builder g, whatever the file imports: it is
    never retargeted to the imported agent, and the builder not declaring it is `undeclared_node`
    (D32). The file-level handoff to the same name is still the import."""
    _write(tmp_path, {"main.py": "from workers import worker\n", "workers.py": W})
    main_path = tmp_path / "main.py"
    graph_key = f"{main_path}:20"
    main = (main_path, ExtractionResult(
        nodes=[_node("lead", main_path, 5),
               Node(id="g", kind=NodeKind.AGENT, name="g", graph=graph_key,
                    provenance=Provenance(origin="langgraph", file=str(main_path), line=21))],
        edges=[_edge("lead", "worker"), Edge(source="g", target="worker", kind=CALL,
                                             graph=graph_key)],
        agent_refs=[AgentRef(name="worker", line=1)],
        agents={"lead": ["lead"]},
    ))
    units, gaps = _units(tmp_path, main, _workers(tmp_path))
    builder = _unit_with(units, "g")
    assert "worker" not in _ids(builder) and "run_shell" not in _ids(builder)
    assert [g.detail for g in _gaps_of(gaps, "undeclared_node")] == [
        "worker (named by an edge g -> worker)"]
    lead_unit = _unit_with(units, "lead")
    assert ("lead", "worker", CALL) in _edges(lead_unit)
    assert "run_shell" in _ids(lead_unit)
    assert _gaps_of(gaps, "cross_file_agent") == []


# --------------------------------------------------------------------------- on-demand fetch


def test_on_demand_fetch_extracts_the_defining_file_once(tmp_path):
    _write(tmp_path, {"main.py": "from workers import worker, other\n",
                      "workers.py": W + "other = Agent()\n"})
    workers_path, workers = _workers(tmp_path, extra_nodes=[_node("other", tmp_path / "workers.py",
                                                                  12)])
    workers.agents["other"] = ["other"]
    calls: list[str] = []

    def fetch(file: str):
        calls.append(file)
        return workers if Path(file) == workers_path else None

    main = _main(tmp_path, extra_edges=[_edge("lead", "other")])
    main[1].agent_refs.append(AgentRef(name="other", line=1))
    units, gaps = _units(tmp_path, main, fetch=fetch)
    assert gaps == []
    assert len(units) == 1  # a fetched file is content only, never a unit of its own
    assert {"worker", "other", "run_shell"} <= _ids(units[0])
    assert [Path(c).name for c in calls] == ["workers.py"]


def test_on_demand_fetch_refuses_a_skipped_test_file(tmp_path):
    _write(tmp_path, {
        "main.py": "from tests.helpers import worker\n",
        "tests/__init__.py": "",
        "tests/helpers.py": "from agents import Agent\nworker = Agent(name='w')\n",
    })
    main_path = tmp_path / "main.py"
    od = _OnDemand(tmp_path, Config(), _project_index(tmp_path), None, {main_path.resolve()})
    units, gaps = _units(tmp_path, _main(tmp_path), fetch=od.extract)
    _assert_one_gap(gaps, units[0], "worker", "cross_file_agent",
                    "worker: tests/helpers.py is not analyzed "
                    "(skipped test code, or not parseable)")


# --------------------------------------------------------------------------- determinism


def test_shuffled_extraction_order_gives_identical_units(tmp_path):
    _write(tmp_path, {
        "main.py": "from workers import worker\nfrom other import helper\nlead = Agent()\n",
        "workers.py": "from main import lead\n" + W,
        "other.py": "helper = Agent()\n",
    })
    own = _tool("run_shell", tmp_path / "main.py", 4)
    main = _main(tmp_path, extra_nodes=[own], extra_edges=[_edge("lead", "helper")])
    main[1].agent_refs.append(AgentRef(name="helper", line=2))
    workers = _workers(tmp_path, extra_edges=[_edge("worker", "lead")],
                       refs=[AgentRef(name="lead", line=1)])
    other = _workers(tmp_path, name="other.py", agent="helper", tool_line=5)
    extractions = [main, workers, other]

    def run(order):
        units, gaps = _units(tmp_path, *order)
        return (sorted(u.model_dump_json() for u in units),
                sorted(g.model_dump_json() for g in gaps))

    expected = run(extractions)
    rng = random.Random(6)
    for _ in range(5):
        order = extractions[:]
        rng.shuffle(order)
        assert run(order) == expected


# --------------------------------------------------------------------------- 6c fixes
# C1: a ref is only an end of a file-level edge that no file-level node of that file declares.


def _builder_with_worker(main_path: Path, ref_fails: bool = False):
    """main.py: a LangGraph builder fetch -> worker (its own `worker` node, a shell-running body)
    and a file-level `triage` handing off to the imported `worker` (review u_lg / u_lg_fail)."""
    key = f"{main_path}:13"

    def lg(node_id: str, line: int) -> Node:
        return Node(id=node_id, kind=NodeKind.AGENT, name=node_id, graph=key,
                    provenance=Provenance(origin="langgraph", file=str(main_path), line=line))

    return main_path, ExtractionResult(
        nodes=[lg("fetch", 14), lg("worker", 15), _node("triage", main_path, 20)],
        edges=[Edge(source="__start__", target="fetch", kind=CALL, graph=key),
               Edge(source="fetch", target="worker", kind=CALL, graph=key),
               Edge(source="worker", target="__end__", kind=CALL, graph=key),
               _edge("triage", "worker")],
        agent_refs=[AgentRef(name="worker", line=4)],
        agents={"triage": ["triage"]},
    )


def test_ref_named_like_a_builder_node_leaves_the_builder_alone(tmp_path):
    _write(tmp_path, {"main.py": "from workers import worker\n", "workers.py": W})
    units, gaps = _units(tmp_path, _builder_with_worker(tmp_path / "main.py"), _workers(tmp_path))
    assert gaps == []
    builder = _unit_with(units, "fetch")
    assert ("fetch", "worker", CALL) in _edges(builder)
    worker = next(n for n in builder.nodes if n.id == "worker")
    assert worker.graph is not None  # the builder's own node, not the pulled agent
    assert "triage" not in _ids(builder) and "run_shell" not in _ids(builder)  # never joined
    triage = _unit_with(units, "triage")
    assert {("triage", "worker", CALL), ("worker", "run_shell", DELEGATION)} <= _edges(triage)


def test_failed_ref_named_like_a_builder_node_drops_only_the_file_level_edge(tmp_path):
    _write(tmp_path, {"main.py": "from extlib import worker\n"})
    units, gaps = _units(tmp_path, _builder_with_worker(tmp_path / "main.py"))
    assert [(g.kind, g.detail, g.line) for g in gaps] == [
        ("cross_file_agent", "worker: defined outside the scanned code", 4)]
    assert ("fetch", "worker", CALL) in _edges(_unit_with(units, "fetch"))
    assert not any("worker" in (e.source, e.target) for e in _unit_with(units, "triage").edges)


def test_local_node_named_like_a_ref_is_the_node_and_is_pulled_as_content(tmp_path):
    """A file-level node whose id is a ref name is that node (the review's SUSPECTED exclusion):
    not retargeted, and still copied when another file pulls the agent that uses it."""
    _write(tmp_path, {"main.py": "from workers import worker\nlead = Agent()\n",
                      "workers.py": W, "boss.py": "from main import lead\n"})
    main_path, boss_path = tmp_path / "main.py", tmp_path / "boss.py"
    main = (main_path, ExtractionResult(
        nodes=[_node("lead", main_path, 2), _tool("worker", main_path, 3)],
        edges=[_edge("lead", "worker", DELEGATION)],
        agent_refs=[AgentRef(name="worker", line=1)],
        agents={"lead": ["lead"]},
    ))
    boss = (boss_path, ExtractionResult(
        nodes=[_node("boss", boss_path, 3)], edges=[_edge("boss", "lead")],
        agent_refs=[AgentRef(name="lead", line=1)], agents={"boss": ["boss"]},
    ))
    units, gaps = _units(tmp_path, main, _workers(tmp_path), boss)
    assert gaps == []
    for unit in (_unit_with(units, "lead"), _unit_with(units, "boss")):
        assert ("lead", "worker", DELEGATION) in _edges(unit)
        worker = next(n for n in unit.nodes if n.id == "worker")
        assert worker.kind is NodeKind.TOOL and Path(worker.provenance.file).name == "main.py"
        assert "run_shell" not in _ids(unit)


# C2: a variable bound to an agent in several branches is every one of them.


def test_ref_to_a_variable_bound_in_branches_wires_every_agent(tmp_path):
    """Review b_cond: `if ...: worker = Agent(tools=[run_shell]) else: worker = Agent()`."""
    _write(tmp_path, {"main.py": "from workers import worker\n",
                      "workers.py": "if x:\n    worker = Agent()\nelse:\n    worker = Agent()\n"})
    workers_path = tmp_path / "workers.py"
    workers = (workers_path, ExtractionResult(
        nodes=[_node("w1", workers_path, 2), _node("w2", workers_path, 4),
               _tool("run_shell", workers_path, 1)],
        edges=[_edge("w1", "run_shell", DELEGATION)],
        agents={"worker": ["w1", "w2"]},
    ))
    main = _main(tmp_path, extra_edges=[_edge("worker", "lead", DATA_FLOW)])
    units, gaps = _units(tmp_path, main, workers)
    assert gaps == []
    unit = _unit_with(units, "lead")
    assert {("lead", "w1", CALL), ("lead", "w2", CALL), ("w1", "lead", DATA_FLOW),
            ("w2", "lead", DATA_FLOW), ("w1", "run_shell", DELEGATION)} <= _edges(unit)
    assert not any("worker" in (e.source, e.target) for e in unit.edges)


def test_ref_listing_an_undeclared_binding_beside_a_real_one_is_a_gap(tmp_path):
    _write(tmp_path, {"main.py": "from workers import worker\n", "workers.py": W})
    path, workers = _workers(tmp_path)
    workers.agents["worker"] = ["worker", "ghost"]
    units, gaps = _units(tmp_path, _main(tmp_path), (path, workers))
    assert [(g.kind, g.detail) for g in gaps] == [
        ("cross_file_agent", "worker: workers.py:worker (ghost) is not an agent the scanner "
                             "recognizes")]
    assert ("lead", "worker", CALL) in _edges(_unit_with(units, "lead"))


# C3: a weak ref (Pydantic AI `x.run(...)`) is silent when it leads outside the scanned code.


def _weak_main(root: Path, ref: str = "worker"):
    main_path, main = _main(root, ref=ref)
    main.agent_refs = [AgentRef(name=ref, line=1, weak=True)]
    return main_path, main


def test_weak_ref_outside_the_scan_is_silent_and_its_edges_dropped(tmp_path):
    _write(tmp_path, {"main.py": "from extlib import worker\n"})
    units, gaps = _units(tmp_path, _weak_main(tmp_path))
    assert gaps == []
    assert not any("worker" in (e.source, e.target) for e in units[0].edges)


def test_weak_ref_to_a_name_the_module_never_binds_is_silent(tmp_path):
    _write(tmp_path, {"main.py": "lead = Agent()\n"})  # `conn.run(sql)`: `conn` is a local
    units, gaps = _units(tmp_path, _weak_main(tmp_path, ref="conn"))
    assert gaps == []
    assert not any("conn" in (e.source, e.target) for e in units[0].edges)


def test_weak_ref_into_the_scanned_code_reports_its_failure(tmp_path):
    _write(tmp_path, {"main.py": "from db import conn\n", "db.py": "conn = connect()\n"})
    db_path = tmp_path / "db.py"
    units, gaps = _units(tmp_path, _weak_main(tmp_path, ref="conn"),
                         (db_path, ExtractionResult()))
    _assert_one_gap(gaps, units[0], "conn", "cross_file_agent",
                    "conn: db.py:conn is not an agent the scanner recognizes")


def test_weak_ref_with_an_import_gap_reports_it(tmp_path):
    _write(tmp_path, {"main.py": "from workers import nobody\n", "workers.py": "x = 1\n"})
    units, gaps = _units(tmp_path, _weak_main(tmp_path, ref="nobody"))
    _assert_one_gap(gaps, units[0], "nobody", "unresolved_import")


def test_weak_ref_that_resolves_is_pulled(tmp_path):
    _write(tmp_path, {"main.py": "from workers import worker\n", "workers.py": W})
    units, gaps = _units(tmp_path, _weak_main(tmp_path), _workers(tmp_path))
    assert gaps == []
    assert ("worker", "run_shell", DELEGATION) in _edges(_unit_with(units, "lead"))


# C4: single-file mode refuses test code relative to the scan root, as a directory scan does.


def test_on_demand_single_file_mode_refuses_test_code_unless_included(tmp_path):
    _write(tmp_path, {"main.py": "x = 1\n", "test_workers.py": "x = 1\n",
                      "tests/helpers.py": "x = 1\n", "workers.py": "x = 1\n"})
    main_path = tmp_path / "main.py"

    def on_demand(config: Config) -> _OnDemand:
        return _OnDemand(main_path, config, _project_index(main_path), None,
                         {main_path.resolve()})

    refused = on_demand(Config())
    assert refused.extract(str(tmp_path / "test_workers.py")) is None
    assert refused.extract(str(tmp_path / "tests" / "helpers.py")) is None
    assert refused.extract(str(tmp_path / "workers.py")) is not None
    included = on_demand(Config(include_tests=True))
    assert included.extract(str(tmp_path / "test_workers.py")) is not None
    assert included.extract(str(tmp_path / "tests" / "helpers.py")) is not None


def test_single_file_scan_inside_a_tests_dir_judges_paths_from_its_own_directory(tmp_path):
    """The scan root is the file's directory: its own ancestors (`tests/`) never count."""
    _write(tmp_path, {"tests/main.py": "x = 1\n", "tests/workers.py": "x = 1\n"})
    main_path = tmp_path / "tests" / "main.py"
    od = _OnDemand(main_path, Config(), _project_index(main_path), None, {main_path.resolve()})
    assert od.extract(str(tmp_path / "tests" / "workers.py")) is not None


# C5: mutation-revealed gaps in the pull tests.


def test_breadth_first_pull_takes_the_shortest_route_to_a_shared_agent(tmp_path):
    """Diamond: main -> x -> t (2 pulls) and main -> y1 -> ... -> y5 -> t (6 pulls, past the
    limit). `t` is pulled at depth 2, so the long route wires to it with no "nested deeper" gap
    (depth first, the long route would reach `t` first and cut it)."""
    files = {"main.py": "from x import x\nfrom y1 import y1\n", "t.py": "t = Agent()\n"}
    lead = _main(tmp_path, ref="x", extra_edges=[_edge("lead", "y1")])
    lead[1].agent_refs.append(AgentRef(name="y1", line=2))
    extractions = [lead]
    t_path = tmp_path / "t.py"
    extractions.append((t_path, ExtractionResult(
        nodes=[_node("t", t_path, 1), _tool("run_shell", t_path, 2)],
        edges=[_edge("t", "run_shell", DELEGATION)], agents={"t": ["t"]})))
    for name, nxt in (("x", "t"), ("y1", "y2"), ("y2", "y3"), ("y3", "y4"), ("y4", "y5"),
                      ("y5", "t")):
        path = tmp_path / f"{name}.py"
        files[path.name] = f"from {nxt} import {nxt}\n{name} = Agent()\n"
        extractions.append((path, ExtractionResult(
            nodes=[_node(name, path, 2)], edges=[_edge(name, nxt)],
            agent_refs=[AgentRef(name=nxt, line=1)], agents={name: [name]})))
    _write(tmp_path, files)
    units, gaps = _units(tmp_path, *extractions)
    assert gaps == []
    unit = _unit_with(units, "lead")
    assert {("x", "t", CALL), ("y5", "t", CALL), ("t", "run_shell", DELEGATION)} <= _edges(unit)


def test_collision_renames_the_pulled_agents_own_edge_sources(tmp_path):
    """main defines its own `worker` and imports the other as `w`: the pulled one is
    `worker@workers.py`, and its tool edge leaves from it, never from main's `worker`."""
    _write(tmp_path, {"main.py": "from workers import worker as w\n", "workers.py": W})
    main_path = tmp_path / "main.py"
    main = _main(tmp_path, ref="w", extra_nodes=[_node("worker", main_path, 9)],
                 extra_edges=[_edge("lead", "worker")])
    units, gaps = _units(tmp_path, main, _workers(tmp_path))
    assert gaps == []
    unit = _unit_with(units, "lead")
    assert {("lead", "worker@workers.py", CALL),
            ("worker@workers.py", "run_shell", DELEGATION)} <= _edges(unit)
    assert ("worker", "run_shell", DELEGATION) not in _edges(unit)


def test_pulled_content_is_transitive_within_the_defining_file(tmp_path):
    """The imported agent hands off to a helper agent of its own file, whose tool is the sink."""
    _write(tmp_path, {"main.py": "from workers import worker\n", "workers.py": W})
    workers_path = tmp_path / "workers.py"
    workers = (workers_path, ExtractionResult(
        nodes=[_node("worker", workers_path, 9), _node("helper", workers_path, 8),
               _tool("run_shell", workers_path, 3)],
        edges=[_edge("worker", "helper"), _edge("helper", "run_shell", DELEGATION)],
        agents={"worker": ["worker"], "helper": ["helper"]},
    ))
    units, gaps = _units(tmp_path, _main(tmp_path), workers)
    assert gaps == []
    unit = _unit_with(units, "lead")
    assert {"worker", "helper", "run_shell"} <= _ids(unit)
    assert {("worker", "helper", CALL), ("helper", "run_shell", DELEGATION)} <= _edges(unit)


# --------------------------------------------------------------------------- end to end
# These go through the real parsers: they pass once the parsers emit `agent_refs` / `agents`.


def _openai_project(tmp_path: Path) -> Path:
    _write(tmp_path, {
        "main.py": """\
            import requests
            from agents import Agent, function_tool

            from workers import worker


            @function_tool
            def fetch(url: str) -> str:
                \"\"\"Fetch a web page.\"\"\"
                return requests.get(url).text


            lead = Agent(name="Lead", tools=[fetch], handoffs=[worker])
        """,
        "workers.py": """\
            import subprocess

            from agents import Agent, function_tool


            @function_tool
            def run_shell(command: str) -> str:
                \"\"\"Run a shell command.\"\"\"
                return subprocess.run(command, shell=True, capture_output=True).stdout.decode()


            worker = Agent(name="Worker", tools=[run_shell])
        """,
    })
    return tmp_path


def _assert_cross_file_path(result):
    gaps = [g for g in result.unresolved if g.kind in ("undeclared_node", "cross_file_agent")]
    assert gaps == []
    paths = [f.path for f in result.findings if f.rule_id == "confused-deputy"]
    assert any({"fetch", "lead", "worker", "run_shell"} <= set(p) for p in paths), paths


def test_end_to_end_directory_scan_follows_the_imported_handoff(tmp_path):
    _assert_cross_file_path(scan_path(_openai_project(tmp_path)))


def test_end_to_end_single_file_scan_pulls_from_its_directory(tmp_path):
    _assert_cross_file_path(scan_path(_openai_project(tmp_path) / "main.py"))
