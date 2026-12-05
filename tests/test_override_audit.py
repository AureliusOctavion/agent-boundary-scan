"""Findings cleared by a `trusted_boundaries` override are reported as suppressed (bug 3, D8).

DESIGN.md §3 promised every override-cleared finding is labeled so the override is auditable; in
fact the finding vanished from console, JSON and SARIF. Suppressed findings never affect the exit
code (that is the point of the override), but they must be visible in every format.
"""

import json
import shutil
from pathlib import Path

from typer.testing import CliRunner

from agent_boundary_scan.cli import app
from agent_boundary_scan.config import Config
from agent_boundary_scan.pipeline import scan_path

runner = CliRunner()
_FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "vulnerable"


def _project(tmp_path, overrides):
    shutil.copy(_FIXTURE / "confused_deputy_langgraph.py", tmp_path / "graph.py")
    lines = "".join(f"  - {o}\n" for o in overrides)
    (tmp_path / ".agent-boundary-scan.yml").write_text(f"trusted_boundaries:\n{lines}")
    return tmp_path


def test_override_moves_the_finding_to_suppressed(tmp_path):
    baseline = scan_path(_FIXTURE / "confused_deputy_langgraph.py")
    assert baseline.findings and not baseline.suppressed
    result = scan_path(
        _FIXTURE / "confused_deputy_langgraph.py", Config(trusted_boundaries=["run_command"])
    )
    assert result.findings == []
    assert [f.rule_id for f in result.suppressed] == [f.rule_id for f in baseline.findings]
    assert all(f.suppressed_by == ["run_command"] for f in result.suppressed)


def test_suppressed_findings_do_not_trip_the_gate_but_are_shown(tmp_path):
    root = _project(tmp_path, ["run_command"])
    res = runner.invoke(app, ["scan", str(root)])
    assert res.exit_code == 0
    assert "suppressed by trusted_boundaries" in res.output
    assert "run_command" in res.output


def test_suppressed_findings_are_in_json(tmp_path):
    root = _project(tmp_path, ["run_command"])
    j = json.loads(runner.invoke(app, ["scan", str(root), "-f", "json"]).output)
    assert j["findings"] == []
    assert j["summary"]["suppressed"] == len(j["suppressed"]) >= 1
    assert j["suppressed"][0]["suppressed_by"] == ["run_command"]


def test_suppressed_findings_are_sarif_suppressions(tmp_path):
    root = _project(tmp_path, ["run_command"])
    s = json.loads(runner.invoke(app, ["scan", str(root), "-f", "sarif"]).output)
    results = s["runs"][0]["results"]
    assert results and all(r.get("suppressions") for r in results)
    sup = results[0]["suppressions"][0]
    assert sup["kind"] == "external"
    assert "run_command" in sup["justification"]


def test_unused_override_suppresses_nothing(tmp_path):
    result = scan_path(
        _FIXTURE / "confused_deputy_langgraph.py", Config(trusted_boundaries=["no_such_node"])
    )
    assert result.findings and result.suppressed == []


def test_no_override_means_no_suppressed_section(tmp_path):
    shutil.copy(_FIXTURE / "confused_deputy_langgraph.py", tmp_path / "graph.py")
    res = runner.invoke(app, ["scan", str(tmp_path)])
    assert "suppressed" not in res.output


def test_only_the_cleared_findings_are_suppressed():
    # fastmcp_server has two sinks; trusting one must not list the other as suppressed.
    fixture = _FIXTURE / "fastmcp_server.py"
    result = scan_path(fixture, Config(trusted_boundaries=["run_command"]))
    assert {f.sink_id for f in result.suppressed} == {"run_command"}
    assert "fetch_url" in {f.sink_id for f in result.findings}
    reported = {(f.rule_id, f.sink_id) for f in result.findings}
    assert not reported & {(f.rule_id, f.sink_id) for f in result.suppressed}
