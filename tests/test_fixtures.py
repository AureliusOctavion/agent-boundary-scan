"""Fixture-based validation suite (DESIGN.md §9).

The anti-false-negative / anti-false-positive harness: every fixture in fixtures/vulnerable/ must
flag its intended rule, and every fixture in fixtures/safe/ (each with a real approval/validation
step or an inherently benign shape) must produce no findings at all.
"""

from pathlib import Path

import pytest

from agent_boundary_scan.pipeline import scan_path

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

# fixture filename -> the rule it is designed to trigger
VULNERABLE = {
    "confused_deputy_langgraph.py": "confused-deputy",
    "interprocedural_langgraph.py": "confused-deputy",
    "lethal_trifecta_mcp.json": "lethal-trifecta",
    "cyclic_delegation_langgraph.py": "cyclic-delegation",
    "command_handoff_cycle_langgraph.py": "cyclic-delegation",
    "guardrail_only_langgraph.py": "guardrail-only",
    "fastmcp_server.py": "confused-deputy",
    "openai_agents_handoff.py": "confused-deputy",
    "crewai_crew.py": "confused-deputy",
    "tool_injection_fastmcp.py": "tool-injection",
    "class_based_tool_langgraph.py": "tool-injection",
}

SAFE = [
    "human_approval_langgraph.py",
    "validated_langgraph.py",
    "readonly_mcp.json",
    "react_agent_langgraph.py",
    "interrupt_before_langgraph.py",
]


@pytest.mark.parametrize("filename,rule", VULNERABLE.items())
def test_vulnerable_fixture_flags_its_rule(filename, rule):
    result = scan_path(_FIXTURES / "vulnerable" / filename)
    rules_found = [f.rule_id for f in result.findings]
    assert rule in rules_found, f"{filename}: expected {rule}, got {rules_found}"


@pytest.mark.parametrize("filename", SAFE)
def test_safe_fixture_has_no_findings(filename):
    result = scan_path(_FIXTURES / "safe" / filename)
    detail = [(f.rule_id, f.severity.value, f.path or f.nodes_involved) for f in result.findings]
    assert result.findings == [], f"{filename}: expected no findings, got {detail}"


def _fixture_names(subdir: str) -> set[str]:
    return {p.name for p in (_FIXTURES / subdir).iterdir() if p.suffix in {".py", ".json"}}


def test_all_fixture_files_are_covered():
    # Guard against adding a fixture file that no test references.
    assert _fixture_names("vulnerable") == set(VULNERABLE)
    assert _fixture_names("safe") == set(SAFE)
