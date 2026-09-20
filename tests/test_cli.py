"""Tests for the CLI: rendering formats and the exit-code gate."""

import json

from typer.testing import CliRunner

from agent_boundary_scan.cli import app

runner = CliRunner()


def test_scan_vulnerable_exits_1_and_reports(write_file, vulnerable_langgraph):
    p = write_file("graph.py", vulnerable_langgraph)
    res = runner.invoke(app, ["scan", str(p)])
    assert res.exit_code == 1  # a HIGH+ finding trips the default gate
    assert "confused-deputy" in res.output


def test_scan_safe_exits_0(write_file, safe_langgraph):
    p = write_file("graph.py", safe_langgraph)
    res = runner.invoke(app, ["scan", str(p)])
    assert res.exit_code == 0
    assert "No findings" in res.output


def test_json_format_is_valid(write_file, vulnerable_langgraph):
    p = write_file("graph.py", vulnerable_langgraph)
    res = runner.invoke(app, ["scan", str(p), "--format", "json"])
    payload = json.loads(res.output)
    assert payload["tool"] == "agent-boundary-scan"
    assert payload["summary"]["findings"] >= 1


def test_sarif_format_is_valid(write_file, vulnerable_langgraph):
    p = write_file("graph.py", vulnerable_langgraph)
    res = runner.invoke(app, ["scan", str(p), "--format", "sarif"])
    sarif = json.loads(res.output)
    assert sarif["version"] == "2.1.0"


def test_unknown_format_exits_2(write_file, safe_langgraph):
    p = write_file("graph.py", safe_langgraph)
    res = runner.invoke(app, ["scan", str(p), "--format", "xml"])
    assert res.exit_code == 2


def test_unsupported_file_exits_2(write_file):
    p = write_file("notes.txt", "hi")
    res = runner.invoke(app, ["scan", str(p)])
    assert res.exit_code == 2


def test_invalid_config_file_exits_2_not_a_traceback(write_file, safe_langgraph, tmp_path):
    """A malformed .agent-boundary-scan.yml must be reported like any other bad input, not
    crash with an uncaught ValueError (config resolution happens before scan_path's try/except)."""
    p = write_file("graph.py", safe_langgraph)
    (tmp_path / ".agent-boundary-scan.yml").write_text("trusted_boundaries: [unclosed\n")
    res = runner.invoke(app, ["scan", str(p)])
    assert res.exit_code == 2
    assert isinstance(res.exception, SystemExit)  # a clean typer.Exit, not an uncaught ValueError
    assert "error:" in res.output


def test_fail_on_critical_does_not_trip_on_high_only(write_file, mcp_manifest):
    # An MCP path finding is HIGH (NETWORK_EGRESS); raising the gate to CRITICAL should pass.
    p = write_file("server.json", mcp_manifest)
    high = runner.invoke(app, ["scan", str(p)])
    crit = runner.invoke(app, ["scan", str(p), "--fail-on", "CRITICAL"])
    assert high.exit_code == 1
    assert crit.exit_code == 0


def test_output_to_file(write_file, tmp_path, vulnerable_langgraph):
    p = write_file("graph.py", vulnerable_langgraph)
    out = tmp_path / "report.sarif"
    res = runner.invoke(app, ["scan", str(p), "--format", "sarif", "--output", str(out)])
    assert out.is_file()
    assert json.loads(out.read_text(encoding="utf-8"))["version"] == "2.1.0"
    assert res.exit_code in (0, 1)
