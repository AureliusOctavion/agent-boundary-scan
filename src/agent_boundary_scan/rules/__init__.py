"""Rules stage: trust-boundary detection, taint-path analysis, detection rules, scoring.

boundaries.py detects trust-boundary nodes (DESIGN.md §3). taint.py enumerates source->sink
paths and marks each mitigated/unmitigated (DESIGN.md §4). engine.py applies the four v1 detection
rules (DESIGN.md §5) and scoring.py assigns severity and confidence (DESIGN.md §6) — both Phase 5.
"""

from agent_boundary_scan.rules.boundaries import (
    BoundaryInfo,
    classify_boundary,
    detect_boundaries,
)
from agent_boundary_scan.rules.engine import Finding, run_rules
from agent_boundary_scan.rules.taint import TaintAnalysis, TaintPath, enumerate_taint_paths

__all__ = [
    "BoundaryInfo",
    "classify_boundary",
    "detect_boundaries",
    "TaintAnalysis",
    "TaintPath",
    "enumerate_taint_paths",
    "Finding",
    "run_rules",
]
