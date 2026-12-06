"""Console reporter: human-readable findings report (DESIGN.md §8).

Plain text (no ANSI/rich dependency) so output is deterministic and pipe-friendly.
"""

from __future__ import annotations

from agent_boundary_scan.graph.builder import MCP_CLIENT_ID
from agent_boundary_scan.pipeline import ScanResult
from agent_boundary_scan.rules.scoring import SEVERITY_DESCENDING as _SEVERITY_ORDER

_MAX_UNRESOLVED_SHOWN = 10


def _display(node_id: str) -> str:
    """Internal synthetic ids are an implementation detail; show the name the message uses."""
    return "mcp_client" if node_id == MCP_CLIENT_ID else node_id


def render_console(result: ScanResult) -> str:
    lines: list[str] = []
    n_files = len(result.files_scanned)

    if not result.findings:
        if n_files == 0:
            # "No findings" would read as "clean" when in fact nothing was analyzed at all.
            lines.append(
                "No findings, but NO files were scanned (no .py, .json or TS/JS found) — "
                "nothing was analyzed."
            )
        else:
            lines.append(f"No findings. Scanned {n_files} file(s).")
        _append_suppressed(lines, result)
        _append_footer(lines, result)
        return "\n".join(lines).rstrip()

    counts = dict.fromkeys(_SEVERITY_ORDER, 0)
    for finding in result.findings:
        counts[finding.severity] += 1
    summary = ", ".join(f"{counts[s]} {s.value.lower()}" for s in _SEVERITY_ORDER if counts[s])
    lines.append(f"{len(result.findings)} finding(s) across {n_files} file(s): {summary}")
    lines.append("")

    related = _related(result.findings)
    for i, f in enumerate(result.findings, start=1):
        location = f.file or "?"
        if f.line:
            location = f"{location}:{f.line}"
        lines.append(
            f"{i}. [{f.severity.value}] {f.rule_id}  "
            f"(confidence: {f.confidence.value.lower()}, {f.cwe})  {location}"
        )
        lines.append(f"   {f.message}")
        if f.path:
            lines.append(f"   path: {' -> '.join(_display(n) for n in f.path)}")
        elif f.nodes_involved:
            lines.append(f"   nodes: {', '.join(_display(n) for n in f.nodes_involved)}")
        if len({(s.severity, s.confidence) for s in f.capability_scores}) > 1:
            # Different capabilities of this sink are known with different certainty; show them so
            # a guessed CRITICAL does not hide a certain HIGH (or the reverse).
            parts = ", ".join(
                f"{s.capability.value} {s.severity.value.lower()}/{s.confidence.value.lower()}"
                for s in f.capability_scores
            )
            lines.append(f"   by capability (severity/confidence): {parts}")
        if f.remediation:
            lines.append(f"   fix: {f.remediation}")
        if i in related:
            lines.append(f"   see also: {related[i]}")
        lines.append("")

    _append_suppressed(lines, result)
    _append_footer(lines, result)
    return "\n".join(lines).rstrip() + "\n"


def _related(findings) -> dict[int, str]:
    """Cross-reference a tool's `tool-injection` and `confused-deputy` findings (1-based numbers).

    The same dangerous tool is reported twice on purpose (one fact is "reachable from untrusted
    data", the other is "its own argument is injectable"), and they are fixed differently, so they
    stay separate; this only tells the reader they concern the same tool.
    """
    by_tool: dict[str, dict[str, int]] = {}
    for i, f in enumerate(findings, start=1):
        if f.rule_id == "confused-deputy" and f.sink_id:
            by_tool.setdefault(f.sink_id, {})["confused-deputy"] = i
        elif f.rule_id == "tool-injection" and f.sink_id:
            by_tool.setdefault(f.sink_id, {})["tool-injection"] = i
    out: dict[int, str] = {}
    for rules in by_tool.values():
        if len(rules) == 2:
            cd, ti = rules["confused-deputy"], rules["tool-injection"]
            out[cd] = f"#{ti} (tool-injection, same tool)"
            out[ti] = f"#{cd} (confused-deputy, same tool)"
    return out


def _append_suppressed(lines: list[str], result: ScanResult) -> None:
    if not result.suppressed:
        return
    if lines and lines[-1] != "":
        lines.append("")
    lines.append(
        f"{len(result.suppressed)} finding(s) suppressed by trusted_boundaries overrides "
        f"(not counted for the exit code; review that each override is justified):"
    )
    for f in result.suppressed:
        target = f.sink_id or ", ".join(_display(n) for n in f.nodes_involved)
        lines.append(
            f"  - [{f.severity.value}] {f.rule_id} -> {_display(target)}  "
            f"(override: {', '.join(f.suppressed_by)})"
        )
    lines.append("")


def _append_footer(lines: list[str], result: ScanResult) -> None:
    if result.unresolved:
        lines.append(
            f"{len(result.unresolved)} construct(s) were NOT analyzed (dynamic/unsupported), so "
            f"the results above do not cover them — review manually:"
        )
        for u in result.unresolved[:_MAX_UNRESOLVED_SHOWN]:
            where = f"{u.file or '?'}:{u.line}" if u.line else (u.file or "?")
            lines.append(f"  - {u.kind}: {u.detail}  [{where}]")
        hidden = len(result.unresolved) - _MAX_UNRESOLVED_SHOWN
        if hidden > 0:
            lines.append(f"  ... and {hidden} more (use --format json for the full list)")
    for note in result.notes:
        lines.append(f"note: {note}")
    if result.truncated:
        lines.append("warning: path enumeration was truncated; some paths were not analyzed.")
