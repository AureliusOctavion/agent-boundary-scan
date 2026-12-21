"""End-to-end scan pipeline.

Ties the stages together: discover input files -> extract -> build graph -> detect boundaries ->
taint reachability -> run rules, aggregating findings across all scanned files.

Input handling (v1):
  - a `.py` file is parsed against every Python framework parser (LangGraph, FastMCP, OpenAI Agents
    SDK, CrewAI — each ignores files that aren't its framework); a `.json` file is parsed as an
    MCP manifest; a TypeScript/JavaScript file is parsed as an MCP server when the optional `ts`
    extra is installed, and reported as skipped when it is not (D1).
  - a directory is walked recursively for those files (skipping vendor/cache dirs).
    Files that fail to parse (a non-manifest JSON, a syntax-broken .py) are skipped with a note,
    so one bad file never aborts a directory scan. A single explicitly-named file is strict: a
    parse error is raised, since the user chose that file deliberately.

Each file is its own graph, except MCP tools: every tool registered on one traced server object is
analyzed in that server's graph, whichever file registers it (D17); and LangGraph builders: each
`StateGraph` is its own graph, so two graphs built in one file stay apart (D33). Imports resolve
across the scan's files of the same language (a directory scan's tree, or a single file's own
directory), so a tool defined in another file is analyzed from its real body. An edge naming a node
its graph never declares is reported (`undeclared_node`, D32): the graph builder would otherwise
fill it with an empty node and hide every path through it.

A compiled LangGraph graph used as a node, or run from a node's body, is inlined into the graph
that uses it (D34): its nodes are copied under ids `<node>/<inner>` (D36: plus `@<file>` relative to
the scan root on a collision), the node itself staying as a pass-through into the copy, and it is no
longer analyzed on its own unless nothing else holds it. A builder compiled in several scanned
files pauses only where every one of those compiles pauses (`_combine_compiles`).

An agent imported from another scanned Python file and named by an edge (a handoff, a sub-agent, a
team member, an agent run from a tool's body) is pulled into the graph that names it (D35): the
agent, its tools and its own imported agents, up to 5 pulls deep, keeping their ids (D36 suffix on a
collision). The defining file is still analyzed on its own too, since an agent module can be an
entry point. A reference that cannot be followed is reported as `cross_file_agent` (a weak one, a
Pydantic AI `x.run(...)` receiver, only when it leads into the scanned code). Only a file-level
edge's end that no file-level node of that file declares is the reference: a LangGraph builder's
node or a local node of the same name is never retargeted. A variable bound to agents in several
branches is every one of them: the edges naming it are wired to each.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from agent_boundary_scan.config import Config
from agent_boundary_scan.extraction import parse_mcp_manifest, parse_python_source, typescript
from agent_boundary_scan.extraction.langgraph import _paused_everywhere, compile_sites
from agent_boundary_scan.extraction.project import _MAX_HOPS, ProjectIndex
from agent_boundary_scan.graph.builder import build_graph
from agent_boundary_scan.ir import (
    END_ID,
    START_ID,
    AgentRef,
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Unresolved,
)
from agent_boundary_scan.rules.boundaries import detect_boundaries
from agent_boundary_scan.rules.engine import Finding, finding_sort_key, run_rules
from agent_boundary_scan.rules.taint import enumerate_taint_paths

_SKIP_DIRS = {".venv", "venv", "env", ".git", "__pycache__", "node_modules", ".ruff_cache",
              ".pytest_cache", "build", "dist", ".mypy_cache", ".next"}
_JS_SUFFIXES = (*typescript.TS_SUFFIXES, *typescript.JS_SUFFIXES)
# Type declarations hold no code; minified files are build output.
_JS_IGNORED = (".d.ts", ".d.mts", ".d.cts", ".min.js", ".min.mjs", ".min.cjs")


class ScanResult(BaseModel):
    findings: list[Finding] = Field(default_factory=list)
    # Findings that exist only because of nothing but a `trusted_boundaries` override clearing
    # them: reported (with `suppressed_by`) so every override is auditable, never gating (D8).
    suppressed: list[Finding] = Field(default_factory=list)
    unresolved: list[Unresolved] = Field(default_factory=list)
    files_scanned: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    truncated: bool = False


def scan_path(target: str | Path, config: Config | None = None) -> ScanResult:
    """Run the full analysis over a file or directory. Raises ValueError on an unusable target."""
    config = config or Config()
    p = Path(target)
    files, strict, skipped_tests = _discover(p, include_tests=config.include_tests)

    result = ScanResult()
    if skipped_tests:
        result.notes.append(
            f"skipped {skipped_tests} test file(s) (pass --include-tests to scan them)"
        )
    if any(kind == "javascript" for _, kind in files) and not typescript.available():
        files = _skip_javascript(files, strict, result)
    project = _project_index(p)
    js_project = _js_project(p) if any(kind == "javascript" for _, kind in files) else None
    extractions: list[tuple[str, ExtractionResult]] = []
    python_files: list[Path] = []
    for file_path, kind in files:
        try:
            if kind == "python":
                extraction = parse_python_source(file_path, project)
            elif kind == "javascript":
                extraction = typescript.parse_javascript_source(file_path, js_project)
            else:
                extraction = parse_mcp_manifest(file_path)
        except ValueError as exc:
            if strict:
                raise
            result.notes.append(f"skipped {exc}")  # the message already names the file
            continue
        result.files_scanned.append(str(file_path))
        result.unresolved.extend(extraction.unresolved)
        extractions.append((str(file_path), extraction))
        if kind == "python":
            python_files.append(Path(file_path))
    _combine_compiles(python_files, extractions, project)

    scanned = {Path(f).resolve() for f in result.files_scanned}
    on_demand = _OnDemand(p, config, project, js_project, scanned, python_files)
    root = p if p.is_dir() else p.parent
    for unit in _graph_units(extractions, result.unresolved, root=root, fetch=on_demand.extract,
                             project=project):
        graph = build_graph(unit)
        boundaries = detect_boundaries(graph, config)
        taint = enumerate_taint_paths(graph, boundaries)
        result.notes.extend(taint.notes)
        result.truncated = result.truncated or taint.truncated
        findings = run_rules(graph, taint, boundaries)
        result.findings.extend(findings)
        result.suppressed.extend(_suppressed_by_overrides(graph, config, boundaries, findings))

    result.findings = _unique(sorted(result.findings, key=finding_sort_key))
    result.suppressed = _unique(sorted(result.suppressed, key=finding_sort_key))
    return result


def _unique(findings: list[Finding]) -> list[Finding]:
    """Drop findings identical in every field. Two graphs can report the same one: agents in two
    files that share a tool file each analyze that tool (each file is its own graph)."""
    seen: set[str] = set()
    out = []
    for f in findings:
        key = f.model_dump_json()
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def _combine_compiles(
    python_files: list[Path], extractions: list[tuple[str, ExtractionResult]],
    project: ProjectIndex,
) -> None:
    """D34 across files: a LangGraph builder compiled in several scanned files pauses only where
    every compile pauses, wherever it is compiled.

    The defining file's parser applied its own compiles' pauses; a builder some other scanned file
    compiles (`from graph_def import builder; builder.compile()`) has its pause points recomputed
    over every compile site, so an unpaused compile elsewhere removes a pause, and a pause the
    importer's compile has applies when the defining file never compiles. Builders compiled only
    in their own file keep exactly what the parser set. Only graph nodes (AGENT nodes of that
    builder) carry compile pauses; a tool's approval (D19) is not touched.
    """
    sites: dict[str, list[set[str]]] = defaultdict(list)
    external: set[str] = set()
    for path in python_files:
        try:
            module = project.module(path)
        except (ValueError, OSError):
            continue
        for key, names in compile_sites(module):
            sites[key].append(set(names))
            if key.rsplit(":", 1)[0] != str(module.path):
                external.add(key)
    if not external:
        return
    paused = {key: _paused_everywhere(sites[key]) for key in sorted(external)}
    for _, extraction in extractions:
        for node in extraction.nodes:
            if node.graph in paused and node.kind is NodeKind.AGENT:
                node.is_interrupt_point = node.id in paused[node.graph]


_Group = tuple[str, str]  # ("file", path) or ("graph", builder key)


def _graph_units(
    extractions: list[tuple[str, ExtractionResult]],
    unresolved: list[Unresolved],
    root: Path | None = None,
    fetch: Callable[[str], ExtractionResult | None] | None = None,
    project: ProjectIndex | None = None,
) -> list[ExtractionResult]:
    """What to analyze as one graph each.

    - Every file, minus its MCP tools whose server was traced and its LangGraph builders' nodes.
    - One graph per server (D17) holding those tools, wherever they were registered. A tool an edge
      of its own file refers to stays in that file's graph. Tool names are node ids, so a server's
      tools must be unique: the first registration in file and line order is kept and the others
      are reported, as a duplicate within one file already is.
    - One graph per LangGraph builder (D33), holding the nodes and edges tagged with its key.

    No edge is ever cut: a graph with an edge naming a node that only another graph of the same
    file declares (a builder passed to a helper that adds its edges, a node routing to its parent
    graph) is joined with that graph. Then compiled subgraphs are inlined into the graphs that use
    them (D34, `_inline_subgraphs`), agents imported from other files are pulled into the graphs
    whose edges name them (D35, `_ImportedAgents`, resolved through `project`), and every edge
    endpoint still undeclared is reported as `undeclared_node` (D32). `root` is the scan root, for
    the D36 id suffix and for keys in gap details; `fetch` extracts a file the scan did not, for a
    subgraph's or an imported agent's content only (see `_OnDemand`).
    """
    servers: dict[str, list[Node]] = defaultdict(list)
    groups: dict[_Group, tuple[dict[str, Node], list[tuple[str, Edge]]]] = {}
    declared: dict[str, dict[str, set[_Group]]] = defaultdict(lambda: defaultdict(set))
    refs = {path: _live_refs(extraction) for path, extraction in extractions}
    for path, extraction in extractions:
        wired = {e.source for e in extraction.edges} | {e.target for e in extraction.edges}
        for node in extraction.nodes:
            if node.graph is None and node.server is not None and node.id not in wired:
                servers[node.server].append(node)
                continue
            key: _Group = ("file", path) if node.graph is None else ("graph", node.graph)
            groups.setdefault(key, ({}, []))[0].setdefault(node.id, node)
            declared[path][node.id].add(key)
        for edge in extraction.edges:
            key = ("file", path) if edge.graph is None else ("graph", edge.graph)
            groups.setdefault(key, ({}, []))[1].append((path, edge))

    parent = {key: key for key in groups}

    def find(key: _Group) -> _Group:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for key, (nodes, edges) in groups.items():
        for path, edge in edges:
            for end in (edge.source, edge.target):
                if end in nodes or end in _CONTROL_IDS:
                    continue
                if edge.graph is None and end in refs[path]:
                    continue  # an imported agent (D35), not a builder's node of the same name
                for other in sorted(declared[path].get(end, ())):
                    a, b = find(key), find(other)
                    if a != b:
                        parent[max(a, b)] = min(a, b)

    joined: dict[_Group, tuple[dict[str, Node], list[tuple[str, Edge]]]] = {}
    members: dict[_Group, list[_Group]] = defaultdict(list)
    for key, (nodes, edges) in groups.items():
        members[find(key)].append(key)
        into_nodes, into_edges = joined.setdefault(find(key), ({}, []))
        for node_id, node in nodes.items():
            if node_id in into_nodes:  # two joined builders reuse a name: first one kept
                unresolved.append(Unresolved(
                    kind="duplicate_node_name", detail=node_id,
                    file=node.provenance.file, line=node.provenance.line,
                ))
                continue
            into_nodes[node_id] = node
        into_edges.extend(edges)
    imported = _ImportedAgents(extractions, unresolved, root, fetch, project)
    units = _inline_subgraphs(joined, members, extractions, unresolved, root, fetch,
                              imported.pull_unit)
    for key in sorted(servers):
        tools: dict[str, Node] = {}
        for node in sorted(servers[key], key=lambda n: (n.provenance.file, n.provenance.line or 0)):
            if node.id in tools:
                unresolved.append(Unresolved(
                    kind="duplicate_tool_name",
                    detail=node.id,
                    file=node.provenance.file,
                    line=node.provenance.line,
                ))
                continue
            tools[node.id] = node
        units.append(imported.pull_unit(ExtractionResult(nodes=list(tools.values())), []))
    unresolved.extend(_undeclared(units))
    return [unit for unit, _ in units]


_CONTROL_IDS = frozenset({START_ID, END_ID})
_Unit = tuple[ExtractionResult, list[tuple[str, Edge]]]


# --------------------------------------------------------------------------- D34: subgraphs

_MAX_SUBGRAPH_DEPTH = 8


@dataclass
class _Subgraph:
    """What inlining builder K copies: its nodes and edges, the nodes reached from them by
    non-CALL edges of the same file (the tools its agents use), and where control enters and
    leaves it."""

    file: str
    nodes: list[Node]
    edges: list[tuple[str, Edge]]
    entries: list[str]
    exits: list[str]


def _subgraph_contents(extractions: list[tuple[str, ExtractionResult]]) -> dict[str, _Subgraph]:
    contents: dict[str, _Subgraph] = {}
    for path, extraction in extractions:
        keys = {n.graph for n in extraction.nodes} | {e.graph for e in extraction.edges}
        ungrouped: dict[str, Node] = {}
        for n in extraction.nodes:
            if n.graph is None:
                ungrouped.setdefault(n.id, n)
        for key in sorted(k for k in keys if k is not None and k not in contents):
            own: dict[str, Node] = {}
            for n in extraction.nodes:
                if n.graph == key:
                    own.setdefault(n.id, n)
            nodes = dict(own)
            edges = [e for e in extraction.edges if e.graph == key]
            # The tools (and anything else) its nodes reach by delegation or data flow.
            extra = [e for e in extraction.edges
                     if e.kind is not EdgeKind.CALL and e.graph is None]
            changed = True
            while changed:
                changed = False
                for e in [*edges, *extra]:
                    if (e.kind is EdgeKind.CALL or e.source not in nodes
                            or e.target in nodes or e.target not in ungrouped):
                        continue
                    nodes[e.target] = ungrouped[e.target]
                    changed = True
            edges += [e for e in extra if e.source in nodes and e.target in nodes]
            contents[key] = _content(path, key, own, nodes, edges)
    return contents


def _content(
    path: str, key: str, own: dict[str, Node], nodes: dict[str, Node], edges: list[Edge]
) -> _Subgraph:
    entries = {e.target for e in edges if e.source == START_ID and e.target not in _CONTROL_IDS}
    if not entries:  # no START edge: the builder's nodes nothing calls or delegates to
        called = {e.target for e in edges if e.kind is not EdgeKind.DATA_FLOW}
        entries = {n for n in own if n not in called} or set(own)
    called_from = {e.source for e in edges if e.kind is EdgeKind.CALL}
    exits = {e.source for e in edges if e.target == END_ID and e.source not in _CONTROL_IDS}
    # An agent nothing routes on from may end the run (a dynamic route to END): conservative.
    exits |= {i for i, n in nodes.items() if n.kind is NodeKind.AGENT and i not in called_from}
    if not exits:  # a graph whose every node routes on (only dynamically to END): any may end it
        exits = set(own)
    return _Subgraph(
        file=path,
        nodes=[nodes[i] for i in sorted(nodes)],
        edges=[(path, e) for e in edges],
        entries=sorted(entries),
        exits=sorted(exits),
    )


def _inline_subgraphs(
    joined: dict[_Group, tuple[dict[str, Node], list[tuple[str, Edge]]]],
    members: dict[_Group, list[_Group]],
    extractions: list[tuple[str, ExtractionResult]],
    unresolved: list[Unresolved],
    root: Path | None,
    fetch: Callable[[str], ExtractionResult | None] | None = None,
    pull: Callable[[ExtractionResult, list[tuple[str, Edge]]], _Unit] | None = None,
) -> list[_Unit]:
    """D34: a node whose action is a compiled graph leads, as a pass-through, into a copy of that
    graph; a node whose body runs one delegates to a copy of it. Copies are namespaced
    `<node>/<inner>` (D36: plus `@<file>` on a collision), recursively, up to `_MAX_SUBGRAPH_DEPTH`
    levels and `_MAX_INLINED_NODES` copied nodes per unit.

    A builder inlined somewhere with no recursion, depth or size cut inside the copy is not also
    analyzed on its own (its findings would be reported twice), unless union-find joined it with
    another group.

    `pull` (D35) brings a unit's imported agents in after its own inlining; the pulled nodes that
    run or invoke a compiled graph are then inlined too (only they: `_inline_unit(done=...)`).
    """
    contents = _subgraph_contents(extractions)
    loaded: set[str] = set()

    def load(key: str) -> None:
        """A key whose file the scan did not extract (a single-file scan's import): extract it on
        demand, for its content only. It is never a unit of its own; its gaps are not reported."""
        file = key.rsplit(":", 1)[0]
        if fetch is None or file in loaded:
            return
        loaded.add(file)
        extraction = fetch(file)
        if extraction is not None:
            for k, content in _subgraph_contents([(file, extraction)]).items():
                contents.setdefault(k, content)
    built: list[tuple[_Group, _Unit, set[str]]] = []
    gaps: dict[_Group, list[Unresolved]] = {}
    for key, (nodes, edges) in joined.items():  # file order: deterministic
        gaps[key] = []
        in_unit = {g[1] for g in members[key] if g[0] == "graph"}
        unit_nodes, unit_edges, inlined = _inline_unit(
            dict(nodes), list(edges), contents, gaps[key], root, load, in_unit
        )
        unit = (ExtractionResult(nodes=list(unit_nodes.values()), edges=[e for _, e in unit_edges]),
                unit_edges)
        if pull is not None:
            pulled, pulled_edges = pull(*unit)
            if len(pulled.nodes) > len(unit_nodes):
                unit_nodes, unit_edges, more = _inline_unit(
                    {n.id: n for n in pulled.nodes}, pulled_edges, contents, gaps[key], root,
                    load, in_unit, done=set(unit_nodes),
                )
                inlined |= more
                unit = (ExtractionResult(nodes=list(unit_nodes.values()),
                                         edges=[e for _, e in unit_edges]), unit_edges)
            else:
                unit = (pulled, pulled_edges)
        built.append((key, unit, inlined))

    # `inlined`: keys copied at least once with no recursion, depth or size cut inside that copy.
    # A key only ever copied with a cut inside keeps its own unit: duplicates beat losses.
    inlined_anywhere = set().union(*(inlined for _, _, inlined in built))
    candidates = {
        key for key, _, _ in built
        if key[0] == "graph" and key[1] in inlined_anywhere and members[key] == [key]
    }
    # Every candidate is covered by a kept unit: a clean copy of U holds clean copies of all U
    # inlines (a cut inside marks every copy around it), and following "inlined cleanly in" from
    # a candidate ends at a unit that is not one (a cycle would be a recursion cut).
    kept = {key for key, _, _ in built if key not in candidates}
    for key, _, _ in built:  # a dropped unit's gaps are reported by the copies that replace it
        if key in kept:
            unresolved.extend(gaps[key])
    return [unit for key, unit, _ in built if key in kept]


_MAX_INLINED_NODES = 5000  # copied nodes per unit; wide nesting grows exponentially


def _inline_unit(
    nodes: dict[str, Node],
    edges: list[tuple[str, Edge]],
    contents: dict[str, _Subgraph],
    unresolved: list[Unresolved],
    root: Path | None,
    load: Callable[[str], None] | None = None,
    in_unit: set[str] | None = None,
    done: set[str] | None = None,
) -> tuple[dict[str, Node], list[tuple[str, Edge]], set[str]]:
    """Inline every subgraph container and body invocation of one unit, nested ones included.
    Returns the unit's nodes and edges and the keys inlined with no cut inside the copy.

    A container N stays, as an empty pass-through node with its flags (an interrupt, an override
    naming it still apply): N -> each entry (CALL), then each exit -> each of N's successors, with
    the kinds of N's outgoing edges, which are removed. Nothing goes back into N, so no cycle is
    added. A builder already in this unit (`in_unit`, joined by union-find) is wired to as it is,
    not copied. Pending items are a queue, edges are indexed by source: linear in what is copied.
    `done` are nodes already inlined by an earlier call on this unit: they are not queued again.
    """
    in_unit = in_unit or set()
    store = list(edges)
    dead: set[int] = set()
    outgoing: dict[str, list[int]] = defaultdict(list)
    for index, (_, e) in enumerate(store):
        outgoing[e.source].append(index)

    def add(path: str, edge: Edge) -> None:
        outgoing[edge.source].append(len(store))
        store.append((path, edge))

    # The builder keys a node sits inside (its own graph, then each subgraph it was copied from),
    # and the copies (instance numbers) it sits inside, to mark a copy cut.
    chain = {i: ((n.graph,) if n.graph else ()) for i, n in nodes.items()}
    within: dict[str, tuple[int, ...]] = dict.fromkeys(nodes, ())
    instances: list[str] = []
    cut: set[int] = set()
    copied_total = 0
    passed: dict[str, list[str]] = {}  # a processed container -> the exits that now lead on

    def expand(exits: list[str]) -> list[str]:
        """An exit that is a container already inlined has lost its outgoing edges to its copy's
        exits: lead from those instead."""
        out: list[str] = []
        for s in exits:
            for t in (expand(passed[s]) if s in passed else [s]):
                if t not in out:
                    out.append(t)
        return out

    def items(node_ids) -> list[tuple[str, int, str]]:
        return sorted(
            [(i, 0, nodes[i].subgraph) for i in node_ids if nodes[i].subgraph]
            + [(i, 1, k) for i in node_ids for k in sorted(set(nodes[i].invokes_subgraphs))]
        )

    queue = deque(items([i for i in nodes if i not in (done or ())]))
    while queue:
        node_id, invocation, key = queue.popleft()
        node = nodes[node_id]
        if key not in contents and load is not None:
            load(key)
        content = contents.get(key)
        joined = key in in_unit and content is not None and key not in chain[node_id]
        if key in chain[node_id]:
            detail = f"{node_id}: recursive subgraph {_shown(key, root)}"
        elif joined:
            detail = None
        elif len(chain[node_id]) - (1 if node.graph else 0) >= _MAX_SUBGRAPH_DEPTH:
            detail = f"{node_id}: subgraph nesting deeper than {_MAX_SUBGRAPH_DEPTH}"
        elif content is None:
            detail = f"{node_id}: compiled subgraph {_shown(key, root)} not found"
        elif copied_total + len(content.nodes) > _MAX_INLINED_NODES:
            detail = f"{node_id}: subgraph inlining stopped at {_MAX_INLINED_NODES} copied nodes"
        else:
            detail = None
        if detail is not None:  # the node stays as it was, empty: reported, never silent
            if "not found" not in detail:
                cut.update(within[node_id])
            unresolved.append(Unresolved(
                kind="unresolved_node_action", detail=detail,
                file=node.provenance.file, line=node.provenance.line,
            ))
            continue
        assert content is not None
        if joined:  # already in this unit: wire to its own nodes
            entries, exits = content.entries, expand(content.exits)
        else:
            instances.append(key)
            entries, exits, copied, copied_edges = _copy(node, content, nodes, unresolved, root)
            copied_total += len(copied)
            for new_id in copied:
                chain[new_id] = (*chain[node_id], key)
                within[new_id] = (*within[node_id], len(instances) - 1)
            for path, e in copied_edges:
                add(path, e)
            queue.extend(items(copied))
        if invocation:  # the node delegates to the subgraph, which returns its result
            for t in entries:
                add(content.file, Edge(source=node_id, target=t, kind=EdgeKind.DELEGATION,
                                       graph=node.graph))
            for s in exits:
                add(content.file, Edge(source=s, target=node_id, kind=EdgeKind.DATA_FLOW,
                                       graph=node.graph))
            continue
        if not entries:  # nothing inside (START -> END): N stays a plain pass-through
            continue
        passed[node_id] = list(exits)
        successors = [i for i in outgoing.pop(node_id, []) if i not in dead]
        dead.update(successors)
        for t in entries:
            add(content.file, Edge(source=node_id, target=t, kind=EdgeKind.CALL, graph=node.graph))
        for index in successors:
            path, e = store[index]
            for s in exits:
                add(path, Edge(source=s, target=e.target, kind=e.kind, graph=e.graph,
                               handoff=e.handoff))

    inlined = {k for i, k in enumerate(instances) if i not in cut}
    return nodes, [item for i, item in enumerate(store) if i not in dead], inlined


def _copy(
    container: Node,
    content: _Subgraph,
    nodes: dict[str, Node],
    unresolved: list[Unresolved],
    root: Path | None,
) -> tuple[list[str], list[str], list[str], list[tuple[str, Edge]]]:
    """Add a copy of `content` to `nodes`, ids prefixed with the container's. Returns (entries,
    exits, copied node ids, copied edges), all renamed."""
    prefix = f"{container.id}/"
    suffix = f"@{_relative(content.file, root)}"
    outer = set(nodes)
    renamed: dict[str, str] = {}
    copied: list[str] = []
    for inner in content.nodes:
        new_id = prefix + inner.id
        if new_id in nodes:  # D36: an existing node already has that id
            new_id += suffix
        if new_id in nodes:
            unresolved.append(Unresolved(
                kind="duplicate_node_name", detail=new_id,
                file=inner.provenance.file, line=inner.provenance.line,
            ))
            continue
        renamed[inner.id] = new_id
        nodes[new_id] = inner.model_copy(
            deep=True, update={"id": new_id, "graph": container.graph}
        )
        copied.append(new_id)

    lost = {i.id for i in content.nodes} - set(renamed)  # lost to a duplicate name: reported

    def rename(node_id: str) -> str:
        # An end the subgraph never declares: a node of the graph it is inlined into keeps its id
        # (`Command(graph=Command.PARENT, goto=...)`); anything else stays in the subgraph's
        # namespace (reported as undeclared).
        if node_id in renamed:
            return renamed[node_id]
        return node_id if node_id in outer else prefix + node_id

    edges = [
        (path, Edge(source=rename(e.source), target=rename(e.target), kind=e.kind,
                    graph=container.graph, handoff=e.handoff))
        for path, e in content.edges
        if e.source not in _CONTROL_IDS and e.target not in _CONTROL_IDS
        and e.source not in lost and e.target not in lost
    ]
    return ([rename(i) for i in content.entries if i not in lost],
            [rename(i) for i in content.exits if i not in lost], copied, edges)


def _shown(key: str, root: Path | None) -> str:
    """A builder key as output shows it: `<path relative to the scan root>:<line>`, never an
    absolute path (the output must not depend on where the scan ran)."""
    path, _, line = key.rpartition(":")
    return f"{_relative(path, root)}:{line}" if path else key


def _relative(path: str, root: Path | None) -> str:
    try:
        return Path(path).relative_to(root).as_posix() if root is not None else Path(path).name
    except ValueError:
        return Path(path).as_posix()


# --------------------------------------------------------------------------- D35: imported agents

# A node both files define is approved only if every side approves it (D19); its wiring is inferred
# if either side's is (D3).
_BOUNDARY_FLAGS = ("is_interrupt_point", "has_sdk_guardrail", "confirmed_by_input",
                   "has_rejection", "has_allowlist_check")


@dataclass
class _Target:
    """A resolved agent reference: the defining file, as its extraction is keyed, and its agent."""

    file: str
    extraction: ExtractionResult
    agent: str


class _ImportedAgents:
    """D35: a file-level edge naming an `AgentRef` of its file (an agent another file defines,
    imported; never a name a file-level node of that file declares, `_live_refs`) is retargeted
    to a copy of that agent (one edge per agent, when the variable is bound to several in
    branches), pulled into the unit with everything it reaches over its
    file's own edges of every kind (its tools, handoffs, sub-agents, teams). Pulled nodes keep their
    ids; one that is the same definition as a node already in the unit (same provenance file and
    line) is merged into it, a different one becomes `<id>@<file>` (D36), and a second collision is
    `duplicate_node_name`. The pulled agent's own references are followed breadth first, so each
    agent is pulled at its shallowest depth, up to `_MAX_HOPS` pulls deep; one already in the unit
    is wired to, never copied twice (a cross-file cycle stays a cycle).

    A reference that cannot be followed is one `cross_file_agent` gap (or the `ambiguous_import` /
    `unresolved_import` its import gave), and the edges naming it are dropped: the gap stands in for
    them, so no `undeclared_node` is reported for it. A weak reference (`AgentRef.weak`) that
    leads outside the scanned code is silent: its edges are dropped with no gap. Resolutions and
    contents are cached per scan.
    """

    def __init__(
        self,
        extractions: list[tuple[str, ExtractionResult]],
        unresolved: list[Unresolved],
        root: Path | None,
        fetch: Callable[[str], ExtractionResult | None] | None,
        project: ProjectIndex | None,
    ) -> None:
        self._unresolved = unresolved
        self._root = root
        self._fetch = fetch
        self._project = project
        self._files: dict[Path, tuple[str, ExtractionResult]] = {}
        self._refs: dict[str, dict[str, AgentRef]] = {}
        for path, extraction in extractions:
            self._add(path, extraction)
        self._resolved: dict[tuple[str, str], list[_Target]] = {}
        self._declared: dict[str, dict[str, Node]] = {}
        self._contents: dict[tuple[str, str], tuple[list[Node], list[Edge]]] = {}

    def _add(self, path: str, extraction: ExtractionResult) -> tuple[str, ExtractionResult]:
        entry = self._files.setdefault(Path(path).resolve(), (path, extraction))
        self._refs.setdefault(entry[0], _live_refs(entry[1]))
        return entry

    def _is_ref(self, path: str, edge: Edge, end: str) -> bool:
        """C1: only an end of a file-level edge (not a LangGraph builder's) can be a reference,
        and `_live_refs` already left out every name a file-level node of that file declares."""
        return edge.graph is None and end in self._refs.get(path, ())

    def pull(self, units: list[_Unit]) -> list[_Unit]:
        return [self.pull_unit(unit, edges) for unit, edges in units]

    def pull_unit(self, unit: ExtractionResult, edges: list[tuple[str, Edge]]) -> _Unit:
        named = sorted({(path, end) for path, e in edges for end in (e.source, e.target)
                        if self._is_ref(path, e, end)})
        if not named:
            return unit, edges
        nodes = {n.id: n for n in unit.nodes}
        # (file, ref) -> the ids here of every agent it may be (C2: a variable bound in branches);
        # empty when none could be pulled.
        ids: dict[tuple[str, str], list[str]] = {}
        pulled: dict[tuple[str, str], str | None] = {}  # (defining file, agent) -> its id here
        added: list[tuple[str, Edge]] = []
        queue = deque((path, name, 1) for path, name in named)
        while queue:
            path, name, depth = queue.popleft()
            if (path, name) in ids:
                continue
            found: list[str] = []
            for target in self._resolve(path, name):
                agent_key = (target.file, target.agent)
                if agent_key in pulled:
                    here = pulled[agent_key]
                elif depth > _MAX_HOPS:
                    self._fail(path, name, f"imported agents nested deeper than {_MAX_HOPS}")
                    continue
                else:
                    mapping, copied = self._copy(target, nodes)
                    here = pulled[agent_key] = mapping.get(target.agent)
                    for e in copied:  # file-level edges, as `_content` takes them
                        for end in (e.source, e.target):
                            if self._is_ref(target.file, e, end):
                                queue.append((target.file, end, depth + 1))
                        added.append((target.file, e))
                if here is not None and here not in found:
                    found.append(here)
            ids[(path, name)] = found

        def ends(path: str, e: Edge, node_id: str) -> list[str]:
            return ids[(path, node_id)] if self._is_ref(path, e, node_id) else [node_id]

        final: list[tuple[str, Edge]] = []
        present: set[tuple[str, str, EdgeKind, str | None]] = set()
        for index, (path, e) in enumerate([*edges, *added]):
            # One edge per agent each end may be; none for a reference that failed (its gap
            # stands in for the edge).
            for source in ends(path, e, e.source):
                for target_id in ends(path, e, e.target):
                    key = (source, target_id, e.kind, e.graph)
                    if index >= len(edges) and key in present:
                        continue  # a pulled edge the unit already has (pulled back into its file)
                    present.add(key)
                    if (source, target_id) != (e.source, e.target):
                        final.append((path, Edge(source=source, target=target_id, kind=e.kind,
                                                 graph=e.graph, handoff=e.handoff)))
                    else:
                        final.append((path, e))
        return ExtractionResult(nodes=list(nodes.values()), edges=[e for _, e in final]), final

    def _copy(self, target: _Target, nodes: dict[str, Node]) -> tuple[dict[str, str], list[Edge]]:
        """Copy the agent's content into `nodes`. Returns (content id -> id in the unit, the
        content's edges renamed; ends that are references of the defining file keep their name)."""
        content_nodes, content_edges = self._content(target)
        suffix = f"@{_relative(target.file, self._root)}"
        mapping: dict[str, str] = {}
        for node in content_nodes:
            for candidate in (node.id, node.id + suffix):
                existing = nodes.get(candidate)
                if existing is None:  # a copy: graph building classifies its unit's nodes in place
                    nodes[candidate] = node.model_copy(deep=True, update={"id": candidate})
                    mapping[node.id] = candidate
                    break
                if _same_definition(existing, node):
                    nodes[candidate] = _merged(existing, node)
                    mapping[node.id] = candidate
                    break
            else:
                self._gap(Unresolved(kind="duplicate_node_name", detail=node.id + suffix,
                                     file=node.provenance.file, line=node.provenance.line))
        declared = self._declared_in(target.file, target.extraction)

        def lost(node_id: str) -> bool:  # a node lost to a duplicate name: reported above
            return node_id in declared and node_id not in mapping

        copied = []
        for e in content_edges:
            if lost(e.source) or lost(e.target):
                continue
            copied.append(Edge(source=mapping.get(e.source, e.source),
                               target=mapping.get(e.target, e.target), kind=e.kind, graph=e.graph,
                               handoff=e.handoff))
        return mapping, copied

    def _content(self, target: _Target) -> tuple[list[Node], list[Edge]]:
        """The nodes of the defining file's own graph forward reachable from the agent over that
        graph's edges of every kind, references included (an imported team member's edges to the
        others), and the edges leaving them."""
        key = (target.file, target.agent)
        if key not in self._contents:
            declared = self._declared_in(target.file, target.extraction)
            refs = self._refs[target.file]
            edges = [e for e in target.extraction.edges if e.graph is None]
            outgoing: dict[str, list[Edge]] = defaultdict(list)
            for e in edges:
                outgoing[e.source].append(e)
            reached = {target.agent}
            queue = deque([target.agent])
            while queue:
                for e in outgoing[queue.popleft()]:
                    if e.target not in reached and (e.target in refs or e.target in declared):
                        reached.add(e.target)
                        queue.append(e.target)
            self._contents[key] = (  # a declared node is never a reference (`_live_refs`)
                [declared[i] for i in sorted(reached) if i in declared],
                [e for e in edges if e.source in reached],
            )
        return self._contents[key]

    def _declared_in(self, file: str, extraction: ExtractionResult) -> dict[str, Node]:
        """The nodes of a file's own graph (not a LangGraph builder's): where its agents are."""
        if file not in self._declared:
            declared: dict[str, Node] = {}
            for n in extraction.nodes:
                if n.graph is None:
                    declared.setdefault(n.id, n)
            self._declared[file] = declared
        return self._declared[file]

    def _resolve(self, path: str, name: str) -> list[_Target]:
        """Every agent the reference `name` of file `path` may be (C2: each module-level binding
        of the variable that is an agent, in source order), or none (its gap reported once).

        A weak reference (C3, `AgentRef.weak`) that leads outside the scanned code is silent, the
        edges naming it dropped: the name may well not be an agent at all."""
        key = (path, name)
        if key in self._resolved:
            return self._resolved[key]
        ref = self._refs.get(path, {}).get(name)
        weak = ref is not None and ref.weak
        home, variable = (path, name)  # a ref with a `module` names a variable of that module
        if ref is not None and ref.module is not None:
            home, variable = ref.module, ref.name
        targets: list[_Target] = []
        outside = "defined outside the scanned code"
        reason: str | None = outside
        binding = None
        if self._project is not None:
            # The index records import gaps for the file being extracted; keep this lookup's apart.
            saved, self._project.gaps = self._project.gaps, []
            try:
                binding = self._project.resolve_binding(self._project.symbols(Path(home)),
                                                        variable)
            finally:
                gaps, self._project.gaps = self._project.gaps, saved
            # The name neither bound nor imported by its own module: for a weak reference that
            # is outside the scanned code too (a local object, `conn.run(sql)`), not a gap.
            unbound = Unresolved(kind="unresolved_import", detail=variable, file=str(Path(home)))
            for gap in gaps:  # an ambiguous or unresolved import is this reference's gap
                if weak and gap == unbound:
                    continue
                self._gap(gap)
                reason = None
        if binding is not None:
            defining, variable = binding
            shown = _relative(str(defining), self._root)
            entry = self._extraction_of(defining)
            if entry is None:
                reason = f"{shown} is not analyzed (skipped test code, or not parseable)"
            else:
                declared = self._declared_in(*entry)
                listed = list(dict.fromkeys(entry[1].agents.get(variable, [])))
                targets = [_Target(file=entry[0], extraction=entry[1], agent=agent)
                           for agent in listed if agent in declared]
                reason = None
                if not targets:
                    reason = f"{shown}:{variable} is not an agent the scanner recognizes"
                for agent in listed:  # a binding named but never declared, beside real ones
                    if targets and agent not in declared:
                        self._fail(path, name, f"{shown}:{variable} ({agent}) is not an agent "
                                               "the scanner recognizes")
        if reason is not None and not (weak and reason == outside):
            self._fail(path, name, reason)
        self._resolved[key] = targets
        return targets

    def _extraction_of(self, defining: Path) -> tuple[str, ExtractionResult] | None:
        """The scan's extraction of a file, else one fetched on demand (never a skipped test file
        or an unparseable one; its own gaps are not reported)."""
        entry = self._files.get(defining.resolve())
        if entry is None and self._fetch is not None:
            extraction = self._fetch(str(defining))
            if extraction is not None:
                entry = self._add(str(defining), extraction)
        return entry

    def _fail(self, path: str, name: str, reason: str) -> None:
        ref = self._refs.get(path, {}).get(name)
        if ref is not None and ref.module is not None:
            name = f"{ref.name} (in {_relative(ref.module, self._root)})"
        self._gap(Unresolved(kind="cross_file_agent", detail=f"{name}: {reason}", file=path,
                             line=ref.line if ref else None))

    def _gap(self, gap: Unresolved) -> None:
        if gap not in self._unresolved:
            self._unresolved.append(gap)


def _live_refs(extraction: ExtractionResult) -> dict[str, AgentRef]:
    """C1: a file's agent references by name (the first of a name kept), minus every name a
    file-level node of that file declares: an edge end of that name is that node, never the
    import (the parser renames a local node it would collide with, P2)."""
    local = {n.id for n in extraction.nodes if n.graph is None}
    refs: dict[str, AgentRef] = {}
    for r in extraction.agent_refs:
        if r.key not in local:
            refs.setdefault(r.key, r)
    return refs


def _same_definition(a: Node, b: Node) -> bool:
    return (a.provenance.file is not None and a.provenance.file == b.provenance.file
            and a.provenance.line == b.provenance.line)


def _merged(existing: Node, pulled: Node) -> Node:
    update: dict[str, bool] = {f: getattr(existing, f) and getattr(pulled, f)
                               for f in _BOUNDARY_FLAGS}
    update["wiring_inferred"] = existing.wiring_inferred or pulled.wiring_inferred
    if all(getattr(existing, f) == value for f, value in update.items()):
        return existing
    return existing.model_copy(deep=True, update=update)


def _undeclared(
    units: list[tuple[ExtractionResult, list[tuple[str, Edge]]]],
) -> list[Unresolved]:
    """D32: an edge naming a node its graph never declares (an agent defined in another file, a
    construct the parser does not recognize). One entry per file and missing node."""
    gaps: dict[tuple[str, str], Unresolved] = {}
    for unit, edges in units:
        declared = {n.id: n for n in unit.nodes}
        for path, edge in edges:
            for end, other in ((edge.source, edge.target), (edge.target, edge.source)):
                if end in declared or end in _CONTROL_IDS or (path, end) in gaps:
                    continue
                near = declared.get(other)
                gaps[(path, end)] = Unresolved(
                    kind="undeclared_node",
                    detail=f"{end} (named by an edge {edge.source} -> {edge.target})",
                    file=near.provenance.file if near and near.provenance.file else path,
                    line=near.provenance.line if near else None,
                )
    return sorted(gaps.values(), key=lambda u: (u.file or "", u.line or 0, u.detail))


class _OnDemand:
    """Extracts, for a subgraph's (D34) or an imported agent's (D35) content only, a file the scan
    did not: within the import reach (D2: the project index, or the JS project) but not among the
    scanned files, e.g. the file a single-file scan imports its subgraph or agent from. Each file is
    extracted at most once. A file the scan deliberately skipped (a directory scan's test code) or
    could not parse is never extracted here, so its subgraph or agent stays a gap. Test code
    (relative to the scan root) is refused in single-file mode too, unless `--include-tests`, so a
    single-file scan pulls in exactly what a scan of its directory would (C4)."""

    def __init__(self, target: Path, config: Config, project: ProjectIndex,
                 js_project, scanned: set[Path],
                 python_files: list[Path] = ()) -> None:
        self._target = target
        self._config = config
        self._project = project
        self._js_project = js_project
        self._scanned = scanned
        self._cache: dict[Path, ExtractionResult | None] = {}
        self._python_files = python_files
        self._reach: dict[str, set[Path]] = {}

    def _within(self, kind: str, resolved: Path) -> bool:
        if kind not in self._reach:
            project = self._project if kind == "python" else self._js_project
            self._reach[kind] = {f.resolve() for f in project.files} if project else set()
        return resolved in self._reach[kind]

    def extract(self, file: str) -> ExtractionResult | None:
        path = Path(file)
        resolved = path.resolve()
        if resolved in self._scanned:
            return None  # scanned already: its content was there, or its parse failed
        if resolved not in self._cache:
            self._cache[resolved] = self._extract(path, resolved)
        return self._cache[resolved]

    def _extract(self, path: Path, resolved: Path) -> ExtractionResult | None:
        kind = _kind_of(path)
        if not self._config.include_tests:
            # C4: test code relative to the scan root (a single file's own directory in
            # single-file mode), as a directory scan of that root would skip it.
            root = self._target if self._target.is_dir() else self._target.parent
            try:
                if _is_test_path(resolved.relative_to(root.resolve())):
                    return None
            except ValueError:
                return None
        try:
            if kind == "python" and self._within(kind, resolved):
                extraction = parse_python_source(path, self._project)
                # D34 across files, as the scan's own files got: every scanned compile counts
                _combine_compiles([*self._python_files, path], [(str(path), extraction)],
                                  self._project)
                return extraction
            if kind == "javascript" and typescript.available() and self._within(kind, resolved):
                return typescript.parse_javascript_source(path, self._js_project)
        except (ValueError, OSError):
            return None
        return None


def _skip_javascript(
    files: list[tuple[Path, str]], strict: bool, result: ScanResult
) -> list[tuple[Path, str]]:
    """Drop TS/JS files when the parser is not installed, saying so (D1): the count is a note and
    an unresolved construct, so `--strict` fails. A single explicitly-named file is an error."""
    skipped = [f for f, kind in files if kind == "javascript"]
    if strict:
        raise ValueError(
            f"{skipped[0]}: TypeScript/JavaScript analysis needs {typescript.INSTALL_HINT}"
        )
    message = (
        f"{len(skipped)} TypeScript/JavaScript file(s) not analyzed: "
        f"install with {typescript.INSTALL_HINT}"
    )
    result.notes.append(f"skipped {message}")
    result.unresolved.append(Unresolved(kind="typescript_not_analyzed", detail=message))
    return [(f, kind) for f, kind in files if kind != "javascript"]


def _js_project(target: Path) -> typescript.JsProject:
    """The TS/JS files relative imports may resolve to (same reach as the Python index, D2)."""
    root = target if target.is_dir() else target.parent
    return typescript.JsProject([
        f for f in sorted(root.rglob("*"))
        if f.is_file() and _kind_of(f) == "javascript" and not _is_skipped(f.relative_to(root))
    ])


def _project_index(target: Path) -> ProjectIndex:
    """Index of the Python files imports may resolve to (D2): the scanned directory's tree, or for
    a single-file scan the file's own directory tree. Vendor/cache dirs are excluded; test files are
    included, since non-test code may import shared helpers from them."""
    root = target if target.is_dir() else target.parent
    files = [
        f for f in sorted(root.rglob("*.py"))
        if f.is_file() and not _is_skipped(f.relative_to(root))
    ]
    return ProjectIndex(root, files)


def _finding_key(f: Finding) -> tuple:
    return (f.rule_id, f.sink_id, tuple(sorted(f.nodes_involved)))


def _suppressed_by_overrides(graph, config: Config, boundaries, findings) -> list[Finding]:
    """Findings present without the user's `trusted_boundaries` overrides but absent with them.

    Re-runs the analysis on the same graph with overrides disabled (only when an override actually
    matched a node, so the common case costs nothing) and labels each finding that disappeared with
    the override entries that sit on it.
    """
    override_ids = {n for n, b in boundaries.items() if b.kind == "user_override"}
    if not override_ids:
        return []
    baseline_config = config.model_copy(update={"trusted_boundaries": []})
    baseline_boundaries = detect_boundaries(graph, baseline_config)
    baseline_taint = enumerate_taint_paths(graph, baseline_boundaries)
    baseline = run_rules(graph, baseline_taint, baseline_boundaries)

    kept = {_finding_key(f) for f in findings}
    entries = list(dict.fromkeys(config.trusted_boundaries))

    def matching(node_ids: set[str]) -> list[str]:
        names = {graph.nodes[n]["node"].name for n in node_ids} | node_ids
        return [e for e in entries if e in names]

    out: list[Finding] = []
    for f in baseline:
        if _finding_key(f) in kept:
            continue
        on_finding = override_ids & ({*f.path, *f.nodes_involved} | ({f.sink_id} - {None}))
        # An override can clear a finding without sitting on its example path (it blocked the
        # route that was shown, and another route was only possible through it too); fall back to
        # every override that matched a node in this graph.
        f.suppressed_by = matching(on_finding) or matching(override_ids)
        out.append(f)
    return out


def _discover(p: Path, include_tests: bool = False) -> tuple[list[tuple[Path, str]], bool, int]:
    """Return (files as (path, kind), strict, number of test files skipped).

    strict=True for a single explicitly-named file (never filtered: the user chose it). Skip rules
    apply to paths *relative to the scan root*, so the root's own ancestors (e.g. a checkout under
    `~/build/` or `~/env/`) can never cause files to be dropped.
    """
    if p.is_file():
        kind = _kind_of(p)
        if kind is None:
            raise ValueError(
                f"{p}: unsupported file type (expected .py, .json or TypeScript/JavaScript)"
            )
        return [(p, kind)], True, 0
    if p.is_dir():
        files: list[tuple[Path, str]] = []
        skipped_tests = 0
        for child in sorted(p.rglob("*")):
            if not child.is_file():
                continue
            relative = child.relative_to(p)
            if _is_skipped(relative):
                continue
            kind = _kind_of(child)
            if kind is None:
                continue
            if not include_tests and _is_test_path(relative):
                skipped_tests += 1
                continue
            files.append((child, kind))
        return files, False, skipped_tests
    raise ValueError(f"{p}: no such file or directory")


def _kind_of(p: Path) -> str | None:
    if p.suffix == ".py":
        return "python"  # LangGraph and/or FastMCP, resolved by parse_python_source
    if p.suffix == ".json":
        # TypeScript project config, read for path aliases (extraction/typescript/tsconfig.py)
        if p.name.startswith(("tsconfig", "jsconfig")):
            return None
        return "mcp"
    if p.suffix in _JS_SUFFIXES and not p.name.endswith(_JS_IGNORED):
        return "javascript"
    return None


def _is_skipped(relative: Path) -> bool:
    return any(part in _SKIP_DIRS for part in relative.parts)


_TEST_DIRS = {"tests", "test", "__tests__"}


def _is_test_path(relative: Path) -> bool:
    """Test code is not deployed, and tests routinely build deliberately-dangerous fake agents
    (a benchmark of three real repos produced only test-file findings), so directory scans skip it
    by default. `relative` is relative to the scan root, so scanning a `tests/` dir itself works."""
    if any(part in _TEST_DIRS for part in relative.parts[:-1]):
        return True
    name = relative.name
    if relative.suffix in _JS_SUFFIXES:
        # `.test-d.ts` / `.spec-d.ts`: type tests (tsd, Vitest typecheck)
        return relative.stem.endswith((".test", ".spec", ".test-d", ".spec-d"))
    return name == "conftest.py" or name.startswith("test_") or name.endswith("_test.py")
