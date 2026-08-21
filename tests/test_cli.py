"""Tests for the CLI: rendering formats and the exit-code gate."""

import json

from tests.test_pipeline import SAFE_LANGGRAPH, VULNERABLE_LANGGRAPH
from typer.testing import CliRunner

from agent_boundary_scan.cli import app

runner = CliRunner()


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_scan_vulnerable_exits_1_and_reports(tmp_path):
    p = _write(tmp_path, "graph.py", VULNERABLE_LANGGRAPH)
    res = runner.invoke(app, ["scan", str(p)])
    assert res.exit_code == 1  # a HIGH+ finding trips the default gate
    assert "confused-deputy" in res.output


def test_scan_safe_exits_0(tmp_path):
    p = _write(tmp_path, "graph.py", SAFE_LANGGRAPH)
    res = runner.invoke(app, ["scan", str(p)])
    assert res.exit_code == 0
    assert "No findings" in res.output


def test_json_format_is_valid(tmp_path):
    p = _write(tmp_path, "graph.py", VULNERABLE_LANGGRAPH)
    res = runner.invoke(app, ["scan", str(p), "--format", "json"])
    payload = json.loads(res.output)
    assert payload["tool"] == "agent-boundary-scan"
    assert payload["summary"]["findings"] >= 1


def test_sarif_format_is_valid(tmp_path):
    p = _write(tmp_path, "graph.py", VULNERABLE_LANGGRAPH)
    res = runner.invoke(app, ["scan", str(p), "--format", "sarif"])
    sarif = json.loads(res.output)
    assert sarif["version"] == "2.1.0"


def test_unknown_format_exits_2(tmp_path):
    p = _write(tmp_path, "graph.py", SAFE_LANGGRAPH)
    res = runner.invoke(app, ["scan", str(p), "--format", "xml"])
    assert res.exit_code == 2


def test_unsupported_file_exits_2(tmp_path):
    p = _write(tmp_path, "notes.txt", "hi")
    res = runner.invoke(app, ["scan", str(p)])
    assert res.exit_code == 2


def test_fail_on_critical_does_not_trip_on_high_only(tmp_path):
    # An MCP path finding is HIGH (NETWORK_EGRESS); raising the gate to CRITICAL should pass.
    manifest = '{"tools": [{"name": "web_fetch", "annotations": {"openWorldHint": true}}, ' \
               '{"name": "send_email", "description": "send an email"}]}'
    p = _write(tmp_path, "server.json", manifest)
    high = runner.invoke(app, ["scan", str(p)])
    crit = runner.invoke(app, ["scan", str(p), "--fail-on", "CRITICAL"])
    assert high.exit_code == 1
    assert crit.exit_code == 0


def test_output_to_file(tmp_path):
    p = _write(tmp_path, "graph.py", VULNERABLE_LANGGRAPH)
    out = tmp_path / "report.sarif"
    res = runner.invoke(app, ["scan", str(p), "--format", "sarif", "--output", str(out)])
    assert out.is_file()
    assert json.loads(out.read_text(encoding="utf-8"))["version"] == "2.1.0"
    assert res.exit_code in (0, 1)
