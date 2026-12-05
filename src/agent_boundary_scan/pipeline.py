"""End-to-end scan pipeline.

Ties the stages together: discover input files -> extract -> build graph -> detect boundaries ->
taint reachability -> run rules, aggregating findings across all scanned files.

Input handling (v1):
  - a `.py` file is parsed against every Python framework parser (LangGraph, FastMCP, OpenAI Agents
    SDK, CrewAI — each ignores files that aren't its framework); a `.json` file is parsed as an
    MCP manifest.
  - a directory is walked recursively for `.py` and `.json` files (skipping vendor/cache dirs).
    Files that fail to parse (a non-manifest JSON, a syntax-broken .py) are skipped with a note,
    so one bad file never aborts a directory scan. A single explicitly-named file is strict: a
    parse error is raised, since the user chose that file deliberately.

Each file is its own graph, but imports resolve across the scan's Python files (a directory scan's
tree, or a single file's own directory; extraction/project.py), so a tool defined in another file
is analyzed from its real body. Merging one graph split across files is roadmap Phase 6.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from agent_boundary_scan.config import Config
from agent_boundary_scan.extraction import parse_mcp_manifest, parse_python_source
from agent_boundary_scan.extraction.project import ProjectIndex
from agent_boundary_scan.graph.builder import build_graph
from agent_boundary_scan.ir import Unresolved
from agent_boundary_scan.rules.boundaries import detect_boundaries
from agent_boundary_scan.rules.engine import Finding, finding_sort_key, run_rules
from agent_boundary_scan.rules.taint import enumerate_taint_paths

_SKIP_DIRS = {".venv", "venv", "env", ".git", "__pycache__", "node_modules", ".ruff_cache",
              ".pytest_cache", "build", "dist", ".mypy_cache"}
_PARSERS = {"python": parse_python_source, "mcp": parse_mcp_manifest}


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
    project = _project_index(p)
    for file_path, kind in files:
        try:
            if kind == "python":
                extraction = parse_python_source(file_path, project)
            else:
                extraction = _PARSERS[kind](file_path)
        except ValueError as exc:
            if strict:
                raise
            result.notes.append(f"skipped {exc}")  # the message already names the file
            continue

        result.files_scanned.append(str(file_path))
        result.unresolved.extend(extraction.unresolved)

        graph = build_graph(extraction)
        boundaries = detect_boundaries(graph, config)
        taint = enumerate_taint_paths(graph, boundaries)
        result.notes.extend(taint.notes)
        result.truncated = result.truncated or taint.truncated
        findings = run_rules(graph, taint, boundaries)
        result.findings.extend(findings)
        result.suppressed.extend(_suppressed_by_overrides(graph, config, boundaries, findings))

    result.findings.sort(key=finding_sort_key)
    result.suppressed.sort(key=finding_sort_key)
    return result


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
            raise ValueError(f"{p}: unsupported file type (expected .py or .json)")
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
        return "mcp"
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
    return name == "conftest.py" or name.startswith("test_") or name.endswith("_test.py")
