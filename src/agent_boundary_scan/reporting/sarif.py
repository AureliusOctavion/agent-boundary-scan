"""SARIF reporter (Phase 6).

Emits spec-compliant SARIF 2.1.0 (not stubbed). Severity -> SARIF `level` plus a numeric
`security-severity` property; confidence -> `properties.precision` (CodeQL convention), so
results rank and sort correctly in GitHub code scanning (DESIGN.md §6, §8).
"""
