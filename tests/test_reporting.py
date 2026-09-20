"""Unit tests for the three reporters (console / JSON / SARIF)."""

import json

from agent_boundary_scan.ir import Confidence, Severity
from agent_boundary_scan.pipeline import ScanResult
from agent_boundary_scan.reporting import render_console, render_json, render_sarif
from agent_boundary_scan.rules.engine import Finding
from agent_boundary_scan.rules.scoring import CWE_BY_RULE


def _finding():
    return Finding(
        rule_id="confused-deputy",
        title="Unvalidated path",
        severity=Severity.CRITICAL,
        confidence=Confidence.LOW,
        cwe="CWE-441",
        message="Untrusted data reaches a shell.",
        source_id="fetch",
        sink_id="act",
        path=["fetch", "act"],
        file="graph.py",
        line=10,
    )


def _result():
    return ScanResult(findings=[_finding()], files_scanned=["graph.py"])


def test_console_reports_finding():
    text = render_console(_result())
    assert "[CRITICAL]" in text
    assert "confused-deputy" in text
    assert "graph.py:10" in text
    assert "fetch -> act" in text


def test_console_no_findings():
    text = render_console(ScanResult(files_scanned=["graph.py"]))
    assert "No findings" in text


def test_json_roundtrips():
    payload = json.loads(render_json(_result()))
    assert payload["summary"]["findings"] == 1
    assert payload["summary"]["by_severity"]["CRITICAL"] == 1
    assert payload["findings"][0]["rule_id"] == "confused-deputy"
    assert payload["findings"][0]["severity"] == "CRITICAL"


def test_sarif_structure_is_spec_shaped():
    sarif = json.loads(render_sarif(_result()))
    assert sarif["version"] == "2.1.0"
    run = sarif["runs"][0]
    assert run["tool"]["driver"]["name"] == "agent-boundary-scan"
    assert len(run["tool"]["driver"]["rules"]) == len(CWE_BY_RULE)

    res = run["results"][0]
    assert res["ruleId"] == "confused-deputy"
    assert res["level"] == "error"  # CRITICAL -> error
    assert res["properties"]["security-severity"] == "9.0"
    assert res["properties"]["precision"] == "low"  # LOW confidence
    loc = res["locations"][0]["physicalLocation"]
    assert loc["artifactLocation"]["uri"] == "graph.py"
    assert loc["region"]["startLine"] == 10


def test_sarif_omits_location_when_no_file():
    f = _finding()
    f.file = None
    sarif = json.loads(render_sarif(ScanResult(findings=[f])))
    assert "locations" not in sarif["runs"][0]["results"][0]


def test_sarif_declares_every_engine_rule_id():
    """Every rule_id the engine can emit (CWE_BY_RULE is the independent registry of them) must
    appear in tool.driver.rules — else that finding's ruleIndex silently resolves to the wrong
    rule (SARIF spec 3.27.5)."""
    sarif = json.loads(render_sarif(ScanResult()))
    declared = {r["id"] for r in sarif["runs"][0]["tool"]["driver"]["rules"]}
    assert declared == set(CWE_BY_RULE)


def test_sarif_rule_index_matches_rule_id_for_every_rule():
    findings = [
        Finding(
            rule_id=rule_id,
            title=rule_id,
            severity=Severity.HIGH,
            confidence=Confidence.LOW,
            cwe=cwe,
            message="m",
        )
        for rule_id, cwe in CWE_BY_RULE.items()
    ]
    sarif = json.loads(render_sarif(ScanResult(findings=findings)))
    rules = sarif["runs"][0]["tool"]["driver"]["rules"]
    for result in sarif["runs"][0]["results"]:
        assert rules[result["ruleIndex"]]["id"] == result["ruleId"]
