"""Regression guard for output determinism.

Set iteration order varies across processes (hash randomization), which previously made the
lethal-trifecta and cyclic-delegation findings non-deterministic. Scanning must produce byte-
identical output regardless of PYTHONHASHSEED, or the tool is unusable as a CI gate.
"""

import os
import subprocess
import sys
from pathlib import Path

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "vulnerable"


def _scan(fixture: Path, hash_seed: str) -> str:
    env = {**os.environ, "PYTHONHASHSEED": hash_seed}
    proc = subprocess.run(
        [sys.executable, "-m", "agent_boundary_scan.cli", "scan", str(fixture), "-f", "json"],
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.stdout


def test_output_is_identical_across_hash_seeds():
    # lethal_trifecta exercises weakly-connected-component iteration (the bug's origin).
    fixture = _FIXTURES / "lethal_trifecta_mcp.json"
    outputs = {_scan(fixture, seed) for seed in ("0", "1", "12345", "99991")}
    assert len(outputs) == 1, "scan output differs across PYTHONHASHSEED values"


def test_cycle_output_is_identical_across_hash_seeds():
    fixture = _FIXTURES / "cyclic_delegation_langgraph.py"
    outputs = {_scan(fixture, seed) for seed in ("0", "1", "12345", "99991")}
    assert len(outputs) == 1
