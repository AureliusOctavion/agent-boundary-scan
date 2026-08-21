"""Integration tests for the end-to-end scan pipeline."""

import pytest

from agent_boundary_scan.config import Config
from agent_boundary_scan.pipeline import scan_path


def test_vulnerable_langgraph_produces_findings(write_file, vulnerable_langgraph):
    p = write_file("graph.py", vulnerable_langgraph)
    result = scan_path(p)
    assert result.files_scanned == [str(p)]
    assert any(f.rule_id == "confused-deputy" for f in result.findings)
    assert any(f.severity.value == "CRITICAL" for f in result.findings)


def test_safe_langgraph_produces_no_findings(write_file, safe_langgraph):
    p = write_file("graph.py", safe_langgraph)
    result = scan_path(p)
    assert result.findings == []


def test_mcp_manifest_produces_findings(write_file, mcp_manifest):
    p = write_file("server.json", mcp_manifest)
    result = scan_path(p)
    assert any(f.rule_id == "confused-deputy" for f in result.findings)


def test_directory_scan_skips_bad_files(write_file, vulnerable_langgraph, mcp_manifest):
    p = write_file("graph.py", vulnerable_langgraph)
    write_file("server.json", mcp_manifest)
    write_file("package.json", '{"name": "not-a-manifest", "version": "1.0"}')
    result = scan_path(p.parent)
    assert len(result.files_scanned) == 2  # the non-manifest json is skipped
    assert any("package.json" in n for n in result.notes)
    assert result.findings


def test_unsupported_single_file_raises(write_file):
    p = write_file("notes.txt", "hello")
    with pytest.raises(ValueError, match="unsupported file type"):
        scan_path(p)


def test_missing_target_raises():
    with pytest.raises(ValueError, match="no such file"):
        scan_path("does/not/exist/here")


def test_user_override_clears_findings(write_file, vulnerable_langgraph):
    p = write_file("graph.py", vulnerable_langgraph)
    # Trusting the sink as a boundary should clear the source->sink finding.
    result = scan_path(p, Config(trusted_boundaries=["act"]))
    assert all(f.rule_id != "confused-deputy" or f.sink_id != "act" for f in result.findings)
