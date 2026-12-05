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


def test_min_confidence_gate_skips_low_confidence_but_still_reports(write_file):
    # A lone write-type MCP tool is flagged at low confidence (hub-as-source, DESIGN.md §10).
    p = write_file(
        "server.json",
        '{"name": "s", "tools": [{"name": "save_note", "description": "Save a note",'
        ' "inputSchema": {"type": "object", "properties": {"t": {"type": "string"}}}}]}',
    )
    default = runner.invoke(app, ["scan", str(p), "-f", "json"])
    gated = runner.invoke(app, ["scan", str(p), "-f", "json", "--min-confidence", "MEDIUM"])
    assert default.exit_code == 1
    assert gated.exit_code == 0
    assert '"findings": []' not in gated.output  # still reported, just not gating
    assert runner.invoke(app, ["scan", str(p), "--min-confidence", "bogus"]).exit_code == 2


def test_output_to_file(write_file, tmp_path, vulnerable_langgraph):
    p = write_file("graph.py", vulnerable_langgraph)
    out = tmp_path / "report.sarif"
    res = runner.invoke(app, ["scan", str(p), "--format", "sarif", "--output", str(out)])
    assert out.is_file()
    assert json.loads(out.read_text(encoding="utf-8"))["version"] == "2.1.0"
    assert res.exit_code in (0, 1)


def test_missing_config_is_a_clean_exit_2_not_a_traceback(write_file, safe_langgraph, tmp_path):
    p = write_file("graph.py", safe_langgraph)
    res = runner.invoke(app, ["scan", str(p), "--config", str(tmp_path / "nope.yml")])
    assert res.exit_code == 2  # must never collide with exit 1 ("findings found")
    assert "cannot read config file" in res.output
    assert "Traceback" not in res.output


def test_unknown_config_key_warns_but_scans(write_file, safe_langgraph, tmp_path):
    p = write_file("graph.py", safe_langgraph)
    cfg = tmp_path / "c.yml"
    cfg.write_text("trusted_boundary: [x]\n", encoding="utf-8")
    res = runner.invoke(app, ["scan", str(p), "--config", str(cfg)])
    assert res.exit_code == 0
    assert "unknown config key" in res.output
    assert "did you mean 'trusted_boundaries'" in res.output


def test_scanning_nothing_is_not_reported_as_a_plain_clean_result(tmp_path):
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    res = runner.invoke(app, ["scan", str(tmp_path)])
    assert res.exit_code == 0
    assert "NO files were scanned" in res.output
    assert "warning: no scannable files" in res.output
    assert "No findings." not in res.output  # the plain-clean sentence must not appear


def test_unresolved_constructs_are_listed_not_just_counted(write_file):
    src = "tools = load_tools()\nagent = create_react_agent(model, tools)\n"
    p = write_file("graph.py", src)
    res = runner.invoke(app, ["scan", str(p)])
    assert "NOT analyzed" in res.output
    assert "dynamic_tool_list: tools" in res.output  # says WHAT and (below) WHERE
    assert "graph.py:2" in res.output


def test_version_flag():
    from agent_boundary_scan import __version__

    res = runner.invoke(app, ["--version"])
    assert res.exit_code == 0
    assert res.output.strip() == f"agent-boundary-scan {__version__}"


def _clean_graph_with_dynamic_tools(write_file):
    src = "tools = load_tools()\nagent = create_react_agent(model, tools)\n"
    return write_file("graph.py", src)


def test_strict_fails_on_unresolved_constructs_but_default_does_not(write_file):
    p = _clean_graph_with_dynamic_tools(write_file)
    assert runner.invoke(app, ["scan", str(p)]).exit_code == 0
    strict = runner.invoke(app, ["scan", str(p), "--strict"])
    assert strict.exit_code == 1
    assert "strict: 1 construct(s) could not be analyzed" in strict.output


def test_strict_fails_when_nothing_was_scanned(tmp_path):
    assert runner.invoke(app, ["scan", str(tmp_path)]).exit_code == 0
    res = runner.invoke(app, ["scan", str(tmp_path), "--strict"])
    assert res.exit_code == 1
    assert "no files were scanned" in res.output


def test_strict_passes_a_genuinely_clean_scan(write_file, safe_langgraph):
    p = write_file("graph.py", safe_langgraph)
    assert runner.invoke(app, ["scan", str(p), "--strict"]).exit_code == 0


def test_strict_can_come_from_config(write_file, tmp_path):
    p = _clean_graph_with_dynamic_tools(write_file)
    (tmp_path / ".agent-boundary-scan.yml").write_text("strict: true\n")
    assert runner.invoke(app, ["scan", str(p)]).exit_code == 1
