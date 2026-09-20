"""Phase 1 smoke test: the package imports and the CLI app is wired up.

This exists so CI has a real (green) test to run before any analysis logic lands. It is
replaced/expanded by the fixture-based validation suite in Phase 7.
"""

import tomllib
from pathlib import Path

import agent_boundary_scan
from agent_boundary_scan.cli import app

_PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def test_version_is_exposed():
    assert agent_boundary_scan.__version__


def test_version_matches_pyproject():
    """__version__ (embedded in every JSON/SARIF report) must match the packaged version — an
    independent source of truth, not a copy of whatever __init__.py currently says."""
    pyproject_version = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["project"]["version"]
    assert agent_boundary_scan.__version__ == pyproject_version


def test_cli_app_exists():
    # Typer app object is importable and named; commands are added in later phases.
    assert app.info.name == "agent-boundary-scan"
