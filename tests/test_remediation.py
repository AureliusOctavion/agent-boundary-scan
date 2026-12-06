"""Every finding must say how to fix it, and the advice must fit the finding.

Expectations here are written from the trust-boundary definition (DESIGN.md §3), not read back from
the advice text: a CODE_EXEC sink must not be told to "allowlist a directory", an SSRF-prone tool
must be told to check the host, and so on. A fixture sweep guards against a rule shipping with no
advice at all.
"""

import json
from pathlib import Path

from agent_boundary_scan.extraction import typescript
from agent_boundary_scan.ir import Capability
from agent_boundary_scan.pipeline import scan_path
from agent_boundary_scan.reporting import render_console, render_json, render_sarif
from agent_boundary_scan.rules import remediation

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "vulnerable"


def _scan_all():
    findings = []
    for fx in sorted(FIXTURES.iterdir()):
        if fx.suffix == ".ts" and not typescript.available():
            continue  # TypeScript analysis is the optional `ts` extra
        findings += scan_path(fx).findings
    return findings


def test_every_finding_from_every_vulnerable_fixture_has_remediation():
    findings = _scan_all()
    assert {f.rule_id for f in findings} == {
        "confused-deputy",
        "lethal-trifecta",
        "cyclic-delegation",
        "guardrail-only",
        "tool-injection",
    }
    missing = [(f.rule_id, f.file) for f in findings if not f.remediation.strip()]
    assert missing == []


def test_advice_is_specific_to_the_sink_capability():
    code = remediation.confused_deputy([Capability.CODE_EXEC], "run_shell")
    files = remediation.confused_deputy([Capability.FILE_WRITE], "save")
    net = remediation.confused_deputy([Capability.NETWORK_EGRESS], "fetch")
    assert "approval" in code and "sandbox" in code and "'run_shell'" in code
    assert "directory" in files and "sandbox" not in files
    assert "allowlist" in net and "metadata" in net


def test_worst_capability_wins_when_a_sink_has_several():
    advice = remediation.confused_deputy(
        [Capability.NETWORK_EGRESS, Capability.CODE_EXEC], "tool"
    )
    assert "sandbox" in advice  # CODE_EXEC advice, not the network advice


def test_tool_injection_advice_targets_the_tool_body():
    assert "shell=False" in remediation.tool_injection([Capability.CODE_EXEC])
    assert "host" in remediation.tool_injection([Capability.NETWORK_EGRESS])
    assert "inside an allowed root" in remediation.tool_injection([Capability.FILE_WRITE])


def test_guardrail_advice_names_the_weak_guard():
    advice = remediation.guardrail_only([Capability.FILE_WRITE], "write_report", "moderation")
    assert "'moderation'" in advice and "bypass" in advice and "'write_report'" in advice


def test_unknown_capability_still_gets_generic_advice():
    assert remediation.confused_deputy([Capability.READ_ONLY_QUERY], "x").startswith("Put a trust")
    assert remediation.tool_injection([]).startswith("In the tool body")


def test_advice_points_at_the_override_config_key_the_loader_accepts():
    from agent_boundary_scan.config import Config

    assert "trusted_boundaries" in Config.model_fields
    assert "trusted_boundaries" in remediation.confused_deputy([Capability.CODE_EXEC], "x")


def test_advice_is_deterministic():
    assert [f.remediation for f in _scan_all()] == [f.remediation for f in _scan_all()]


def test_remediation_reaches_console_json_and_sarif():
    result = scan_path(FIXTURES / "confused_deputy_langgraph.py")
    assert "fix: " in render_console(result)
    assert all(f["remediation"] for f in json.loads(render_json(result))["findings"])
    results = json.loads(render_sarif(result))["runs"][0]["results"]
    props = [r["properties"]["remediation"] for r in results]
    assert props and all(props)


def test_console_does_not_leak_the_internal_mcp_client_id():
    out = render_console(scan_path(FIXTURES / "fastmcp_server.py"))
    assert "__mcp_client__" not in out
    assert "mcp_client -> " in out


def test_console_cross_references_paired_findings_for_the_same_tool():
    out = render_console(scan_path(FIXTURES / "tool_injection_fastmcp.py"))
    assert "see also: #" in out
    assert "(tool-injection, same tool)" in out and "(confused-deputy, same tool)" in out


def test_no_cross_reference_when_only_one_rule_fired():
    out = render_console(scan_path(FIXTURES / "guardrail_only_langgraph.py"))
    assert "see also" not in out


def test_human_approval_is_never_the_first_recommendation():
    """Approval prompts get rubber-stamped, so advice leads with remove/contain/validate."""
    for cap in Capability:
        advice = remediation.confused_deputy([cap], "t")
        if "approval" in advice:
            body = advice.split(":", 1)[1]
            assert body.index("approval") > body.index(";"), (cap, advice)
            assert "last resort" in advice
    for text in (remediation.lethal_trifecta(), remediation.cyclic_delegation()):
        assert "approval" not in text
