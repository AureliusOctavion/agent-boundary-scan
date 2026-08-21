"""Reporting stage: render findings as console table, JSON, and SARIF (Phase 6).

console.py -> human-readable table; json_report.py -> full IR + findings for programmatic
use; sarif.py -> spec-compliant SARIF with severity->level/security-severity and
confidence->precision mappings (DESIGN.md §6, §8).
"""
