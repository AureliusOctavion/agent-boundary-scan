"""Reporting stage: render findings as console table, JSON, and SARIF (Phase 6).

console.py -> human-readable table; json_report.py -> full IR + findings for programmatic
use; sarif.py -> spec-compliant SARIF with severity->level/security-severity and
confidence->precision mappings (DESIGN.md §6, §8).
"""

from agent_boundary_scan.reporting.console import render_console
from agent_boundary_scan.reporting.json_report import render_json
from agent_boundary_scan.reporting.sarif import render_sarif

FORMATS = {"console": render_console, "json": render_json, "sarif": render_sarif}

__all__ = ["render_console", "render_json", "render_sarif", "FORMATS"]
