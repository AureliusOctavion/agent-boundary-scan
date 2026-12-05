"""JSON reporter: full structured output for programmatic use (DESIGN.md §8)."""

from __future__ import annotations

import json

from agent_boundary_scan import __version__
from agent_boundary_scan.pipeline import ScanResult
from agent_boundary_scan.rules.scoring import SEVERITY_DESCENDING as _SEVERITY_ORDER


def render_json(result: ScanResult) -> str:
    counts = {sev.value: 0 for sev in _SEVERITY_ORDER}
    for finding in result.findings:
        counts[finding.severity.value] += 1

    payload = {
        "tool": "agent-boundary-scan",
        "version": __version__,
        "summary": {
            "files_scanned": len(result.files_scanned),
            "findings": len(result.findings),
            "by_severity": counts,
            "truncated": result.truncated,
            "suppressed": len(result.suppressed),
        },
        "findings": [f.model_dump() for f in result.findings],
        "suppressed": [f.model_dump() for f in result.suppressed],
        "unresolved": [u.model_dump() for u in result.unresolved],
        "files_scanned": result.files_scanned,
        "notes": result.notes,
    }
    return json.dumps(payload, indent=2)
