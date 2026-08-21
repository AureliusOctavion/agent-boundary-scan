"""Integration tests for the end-to-end scan pipeline."""

import pytest

from agent_boundary_scan.config import Config
from agent_boundary_scan.pipeline import scan_path

VULNERABLE_LANGGRAPH = '''
from langgraph.graph import StateGraph, START, END

def fetch(state):
    r = requests.get(state["url"])
    return {"data": r.text}

def act(state):
    subprocess.run(state["data"], shell=True)
    return state

g = StateGraph(dict)
g.add_node("fetch", fetch)
g.add_node("act", act)
g.add_edge(START, "fetch")
g.add_edge("fetch", "act")
g.add_edge("act", END)
'''

SAFE_LANGGRAPH = '''
from langgraph.graph import StateGraph, START, END

def read_input(state):
    return {"x": state["input"]}

def gate(state):
    if state["x"] not in ALLOWED:
        raise ValueError("blocked")
    return state

def act(state):
    subprocess.run(["echo", "ok"])
    return state

g = StateGraph(dict)
g.add_node("read_input", read_input)
g.add_node("gate", gate)
g.add_node("act", act)
g.add_edge(START, "read_input")
g.add_edge("read_input", "gate")
g.add_edge("gate", "act")
g.add_edge("act", END)
'''

MCP_MANIFEST = '''
{"tools": [
    {"name": "web_fetch", "annotations": {"openWorldHint": true}},
    {"name": "send_email", "description": "send an email via smtp"}
]}
'''


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_vulnerable_langgraph_produces_findings(tmp_path):
    p = _write(tmp_path, "graph.py", VULNERABLE_LANGGRAPH)
    result = scan_path(p)
    assert result.files_scanned == [str(p)]
    assert any(f.rule_id == "confused-deputy" for f in result.findings)
    assert any(f.severity.value == "CRITICAL" for f in result.findings)


def test_safe_langgraph_produces_no_findings(tmp_path):
    p = _write(tmp_path, "graph.py", SAFE_LANGGRAPH)
    result = scan_path(p)
    assert result.findings == []


def test_mcp_manifest_produces_findings(tmp_path):
    p = _write(tmp_path, "server.json", MCP_MANIFEST)
    result = scan_path(p)
    assert any(f.rule_id == "confused-deputy" for f in result.findings)


def test_directory_scan_aggregates_and_skips_bad_files(tmp_path):
    _write(tmp_path, "graph.py", VULNERABLE_LANGGRAPH)
    _write(tmp_path, "server.json", MCP_MANIFEST)
    _write(tmp_path, "package.json", '{"name": "not-a-manifest", "version": "1.0"}')
    result = scan_path(tmp_path)
    assert len(result.files_scanned) == 2  # the non-manifest json is skipped
    assert any("package.json" in n for n in result.notes)
    assert result.findings


def test_unsupported_single_file_raises(tmp_path):
    p = _write(tmp_path, "notes.txt", "hello")
    with pytest.raises(ValueError, match="unsupported file type"):
        scan_path(p)


def test_missing_target_raises():
    with pytest.raises(ValueError, match="no such file"):
        scan_path("does/not/exist/here")


def test_user_override_clears_findings(tmp_path):
    p = _write(tmp_path, "graph.py", VULNERABLE_LANGGRAPH)
    # Trusting the sink as a boundary should clear the source->sink finding.
    result = scan_path(p, Config(trusted_boundaries=["act"]))
    assert all(f.rule_id != "confused-deputy" or f.sink_id != "act" for f in result.findings)
