"""Console reporter: human-readable findings report (DESIGN.md §8).

Plain text (no ANSI/rich dependency) so output is deterministic and pipe-friendly.
"""

from __future__ import annotations

from agent_boundary_scan.ir import Severity
from agent_boundary_scan.pipeline import ScanResult

_SEVERITY_ORDER = [Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM, Severity.LOW]


def render_console(result: ScanResult) -> str:
    lines: list[str] = []
    n_files = len(result.files_scanned)

    if not result.findings:
        lines.append(f"No findings. Scanned {n_files} file(s).")
        _append_footer(lines, result)
        return "\n".join(lines)

    counts = dict.fromkeys(_SEVERITY_ORDER, 0)
    for finding in result.findings:
        counts[finding.severity] += 1
    summary = ", ".join(f"{counts[s]} {s.value.lower()}" for s in _SEVERITY_ORDER if counts[s])
    lines.append(f"{len(result.findings)} finding(s) across {n_files} file(s): {summary}")
    lines.append("")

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
            lines.append(f"   path: {' -> '.join(f.path)}")
        elif f.nodes_involved:
            lines.append(f"   nodes: {', '.join(f.nodes_involved)}")
        lines.append("")

    _append_footer(lines, result)
    return "\n".join(lines).rstrip() + "\n"


def _append_footer(lines: list[str], result: ScanResult) -> None:
    if result.unresolved:
        lines.append(
            f"{len(result.unresolved)} unresolved construct(s) were not analyzed "
            f"(dynamic/unsupported) — review manually."
        )
    for note in result.notes:
        lines.append(f"note: {note}")
    if result.truncated:
        lines.append("warning: path enumeration was truncated; some paths were not analyzed.")
