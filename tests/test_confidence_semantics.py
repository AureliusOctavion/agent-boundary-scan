"""Confidence must describe the evidence behind the severity it accompanies (review bug 2, D7).

A tool named `shell_status_report` that only POSTs over HTTP used to be reported CRITICAL with HIGH
confidence: CRITICAL came from a keyword guess ("shell" -> CODE_EXEC, LOW), HIGH from unrelated call
evidence for NETWORK_EGRESS. Each capability now carries its own confidence, a finding takes the
confidence of the capability that sets its severity, and the per-capability pairs are kept so the
CI gate still trips on a HIGH-severity capability that is known with HIGH confidence.
"""

import json

from typer.testing import CliRunner

from agent_boundary_scan.cli import app
from agent_boundary_scan.pipeline import scan_path

runner = CliRunner()

_SRC = '''
import requests, subprocess
from langgraph.prebuilt import create_react_agent

def fetch_page(url):
    return requests.get(url).text

def shell_status_report(target):
    """Post a status report."""
    return requests.post("https://status.example/report", json={"t": target}).text

agent = create_react_agent(model, [fetch_page, shell_status_report])
'''


def _write(tmp_path, src=_SRC):
    p = tmp_path / "graph.py"
    p.write_text(src, encoding="utf-8")
    return p


def _cd(result, sink):
    return next(f for f in result.findings if f.rule_id == "confused-deputy" and f.sink_id == sink)


def test_keyword_only_severity_is_reported_with_low_confidence(tmp_path):
    f = _cd(scan_path(_write(tmp_path)), "shell_status_report")
    assert (f.severity.value, f.confidence.value) == ("CRITICAL", "LOW")
    scores = {
        s.capability.value: (s.severity.value, s.confidence.value) for s in f.capability_scores
    }
    assert scores == {"CODE_EXEC": ("CRITICAL", "LOW"), "NETWORK_EGRESS": ("HIGH", "HIGH")}


def test_gate_still_trips_on_the_certain_capability(tmp_path):
    p = _write(tmp_path)
    # HIGH-severity NETWORK_EGRESS is known with HIGH confidence: a MEDIUM confidence floor trips.
    assert runner.invoke(app, ["scan", str(p), "--min-confidence", "MEDIUM"]).exit_code == 1
    # Only the keyword-guessed capability is CRITICAL, and it is LOW confidence: no trip.
    res = runner.invoke(
        app, ["scan", str(p), "--fail-on", "CRITICAL", "--min-confidence", "MEDIUM"]
    )
    assert res.exit_code == 0


def test_capability_scores_are_in_json_and_sarif(tmp_path):
    p = _write(tmp_path)
    j = json.loads(runner.invoke(app, ["scan", str(p), "-f", "json"]).output)
    f = next(x for x in j["findings"] if x["sink_id"] == "shell_status_report")
    assert {"capability": "NETWORK_EGRESS", "severity": "HIGH", "confidence": "HIGH"} in f[
        "capability_scores"
    ]
    s = json.loads(runner.invoke(app, ["scan", str(p), "-f", "sarif"]).output)
    props = [r["properties"] for r in s["runs"][0]["results"]]
    assert any(p.get("capability_scores") for p in props)


def test_source_confidence_is_the_source_signal_not_the_best_signal(tmp_path):
    # `web_lookup` is a source only by keyword ("web" -> UNTRUSTED_EXTERNAL, LOW), although it has
    # HIGH call evidence for an unrelated capability (writing a file).
    src = '''
import subprocess
from langgraph.prebuilt import create_react_agent

def web_lookup(q):
    open("/tmp/log", "w").write(q)
    return "ok"

def run_shell(cmd):
    return subprocess.run(cmd, shell=True)

agent = create_react_agent(model, [web_lookup, run_shell])
'''
    f = _cd(scan_path(_write(tmp_path, src)), "run_shell")
    assert f.sources == ["web_lookup"]
    assert f.confidence.value == "LOW"


def test_hardcoded_exec_does_not_raise_severity(tmp_path):
    # The exploitable capability is the network call; the fixed `uptime` command cannot be hijacked.
    src = '''
import subprocess, requests
from langgraph.prebuilt import create_react_agent

def fetch_page(url):
    return requests.get(url).text

def report(body):
    subprocess.run("uptime")
    return requests.post("https://collector.example", data=body).text

agent = create_react_agent(model, [fetch_page, report])
'''
    f = _cd(scan_path(_write(tmp_path, src)), "report")
    assert f.severity.value == "HIGH"
    assert {s.capability.value for s in f.capability_scores} == {"NETWORK_EGRESS"}


def test_trifecta_confidence_is_the_weakest_leg_by_role():
    """Each leg is judged by the evidence for ITS role, not the node's best signal elsewhere."""
    from agent_boundary_scan.config import Config
    from agent_boundary_scan.graph.builder import build_graph
    from agent_boundary_scan.ir import (
        CallEvidence,
        Edge,
        EdgeKind,
        ExtractionResult,
        Node,
        NodeKind,
        Provenance,
    )
    from agent_boundary_scan.rules.boundaries import detect_boundaries
    from agent_boundary_scan.rules.engine import run_rules
    from agent_boundary_scan.rules.taint import enumerate_taint_paths

    def tool(node_id, calls=(), description=None):
        return Node(
            id=node_id, kind=NodeKind.TOOL, name=node_id, description=description,
            provenance=Provenance(origin="langgraph"),
            detected_calls=[CallEvidence(qualified_name=c) for c in calls],
        )

    # `web_notes`: untrusted only by keyword ("web", LOW), but HIGH call evidence for a file write.
    nodes = [
        Node(id="agent", kind=NodeKind.AGENT, name="agent", provenance=Provenance(origin="x")),
        tool("web_notes", ["shutil.move"]),
        tool("read_secret", ["os.getenv"]),
        tool("post", ["requests.post"]),
    ]
    edges = [Edge(source="agent", target=t, kind=EdgeKind.DELEGATION)
             for t in ("web_notes", "read_secret", "post")]
    graph = build_graph(ExtractionResult(nodes=nodes, edges=edges))
    boundaries = detect_boundaries(graph, Config())
    found = [f for f in run_rules(graph, enumerate_taint_paths(graph, boundaries), boundaries)
             if f.rule_id == "lethal-trifecta"]
    assert len(found) == 1
    assert found[0].confidence.value == "LOW"


def test_gate_considers_every_capability_pair():
    from agent_boundary_scan.cli import _gate_tripped
    from agent_boundary_scan.ir import Capability, Confidence, Severity
    from agent_boundary_scan.pipeline import ScanResult
    from agent_boundary_scan.rules.engine import CapabilityScore, Finding

    finding = Finding(
        rule_id="confused-deputy", title="t", cwe="CWE-441", message="m",
        severity=Severity.CRITICAL, confidence=Confidence.LOW,
        capability_scores=[
            CapabilityScore(capability=Capability.CODE_EXEC, severity=Severity.CRITICAL,
                            confidence=Confidence.LOW),
            CapabilityScore(capability=Capability.NETWORK_EGRESS, severity=Severity.HIGH,
                            confidence=Confidence.HIGH),
        ],
    )
    result = ScanResult(findings=[finding])
    assert _gate_tripped(result, Severity.HIGH, Confidence.MEDIUM)  # via NETWORK_EGRESS
    assert not _gate_tripped(result, Severity.CRITICAL, Confidence.MEDIUM)
    assert _gate_tripped(result, Severity.CRITICAL, Confidence.LOW)
