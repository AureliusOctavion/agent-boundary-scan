"""Phase 1 smoke test: the package imports and the CLI app is wired up.

This exists so CI has a real (green) test to run before any analysis logic lands. It is
replaced/expanded by the fixture-based validation suite in Phase 7.
"""

import agent_boundary_scan
from agent_boundary_scan.cli import app


def test_version_is_exposed():
    assert agent_boundary_scan.__version__ == "0.1.0"


def test_cli_app_exists():
    # Typer app object is importable and named; commands are added in later phases.
    assert app.info.name == "agent-boundary-scan"
