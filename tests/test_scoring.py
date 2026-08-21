"""Unit tests for severity/confidence scoring (DESIGN.md §6)."""

from agent_boundary_scan.ir import Capability, Confidence, Severity
from agent_boundary_scan.rules.scoring import (
    guardrail_severity,
    min_confidence,
    sink_severity,
)


def test_sink_severity_tiers():
    assert sink_severity([Capability.CODE_EXEC]) is Severity.CRITICAL
    assert sink_severity([Capability.CREDENTIAL_ACCESS]) is Severity.CRITICAL
    assert sink_severity([Capability.FILE_WRITE]) is Severity.HIGH
    assert sink_severity([Capability.NETWORK_EGRESS]) is Severity.HIGH
    assert sink_severity([Capability.READ_ONLY_QUERY]) is Severity.LOW


def test_sink_severity_takes_the_worst_capability():
    assert sink_severity([Capability.FILE_READ, Capability.CODE_EXEC]) is Severity.CRITICAL


def test_guardrail_severity_is_one_tier_down_floored_at_medium():
    assert guardrail_severity(Severity.CRITICAL) is Severity.HIGH
    assert guardrail_severity(Severity.HIGH) is Severity.MEDIUM
    assert guardrail_severity(Severity.MEDIUM) is Severity.MEDIUM
    assert guardrail_severity(Severity.LOW) is Severity.MEDIUM


def test_min_confidence_is_weakest_link():
    assert min_confidence([Confidence.HIGH, Confidence.LOW, Confidence.MEDIUM]) is Confidence.LOW
    assert min_confidence([Confidence.HIGH, Confidence.HIGH]) is Confidence.HIGH
    assert min_confidence([Confidence.HIGH, None]) is Confidence.LOW
    assert min_confidence([]) is Confidence.LOW
