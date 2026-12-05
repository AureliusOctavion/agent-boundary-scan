"""SARIF 2.1.0 reporter (DESIGN.md §6, §8).

Real, spec-compliant SARIF so results can be uploaded to GitHub code scanning. Mappings:
  - severity -> result `level` (error/warning/note) + numeric `security-severity` property so GitHub
    ranks findings (CVSS-style bands).
  - confidence -> `properties.precision` (the CodeQL convention: very-high/high/medium/low).

The source->sink path is carried in the message and in `properties.path`. Rich SARIF codeFlows
(per-node thread-flow locations) are a future enhancement and are noted as such in the docs.
"""

from __future__ import annotations

import json

from agent_boundary_scan import __version__
from agent_boundary_scan.ir import Confidence, Severity
from agent_boundary_scan.pipeline import ScanResult

_INFO_URI = "https://github.com/AureliusOctavion/agent-boundary-scan"

_LEVEL = {
    Severity.CRITICAL: "error",
    Severity.HIGH: "error",
    Severity.MEDIUM: "warning",
    Severity.LOW: "note",
}
_SECURITY_SEVERITY = {
    Severity.CRITICAL: "9.0",
    Severity.HIGH: "7.0",
    Severity.MEDIUM: "4.0",
    Severity.LOW: "2.0",
}
_PRECISION = {Confidence.HIGH: "high", Confidence.MEDIUM: "medium", Confidence.LOW: "low"}

# Rule descriptors (order fixes each rule's index in tool.driver.rules).
_RULES = [
    {
        "id": "confused-deputy",
        "name": "ConfusedDeputyPath",
        "shortDescription": "Unvalidated path from an untrusted source to a privileged sink",
        "cwe": "CWE-441",
    },
    {
        "id": "lethal-trifecta",
        "name": "LethalTrifecta",
        "shortDescription": "Untrusted input, private data, and external egress in one subgraph",
        "cwe": "CWE-668",
    },
    {
        "id": "cyclic-delegation",
        "name": "CyclicDelegation",
        "shortDescription": "Agent-to-agent delegation cycle that can bypass per-hop limits",
        "cwe": "CWE-441",
    },
    {
        "id": "guardrail-only",
        "name": "GuardrailOnlyEnforcement",
        "shortDescription": "Only control on an untrusted->privileged path is a bypassable guard",
        "cwe": "CWE-863",
    },
    {
        "id": "tool-injection",
        "name": "ToolInputInjection",
        "shortDescription": "Tool input flows unsanitized to a dangerous sink, directly injectable",
        "cwe": "CWE-77",
    },
]
_RULE_INDEX = {rule["id"]: i for i, rule in enumerate(_RULES)}


def render_sarif(result: ScanResult) -> str:
    driver_rules = [
        {
            "id": rule["id"],
            "name": rule["name"],
            "shortDescription": {"text": rule["shortDescription"]},
            "helpUri": _INFO_URI,
            "properties": {"tags": ["security"], "cwe": rule["cwe"]},
        }
        for rule in _RULES
    ]

    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "agent-boundary-scan",
                        "informationUri": _INFO_URI,
                        "version": __version__,
                        "rules": driver_rules,
                    }
                },
                "results": [_result(f) for f in result.findings]
                + [_suppressed_result(f) for f in result.suppressed],
            }
        ],
    }
    return json.dumps(sarif, indent=2)


def _result(finding) -> dict:
    result: dict = {
        "ruleId": finding.rule_id,
        "ruleIndex": _RULE_INDEX.get(finding.rule_id, 0),
        "level": _LEVEL[finding.severity],
        "message": {"text": finding.message},
        "properties": {
            "security-severity": _SECURITY_SEVERITY[finding.severity],
            "precision": _PRECISION[finding.confidence],
            "severity": finding.severity.value,
            "confidence": finding.confidence.value,
            "cwe": finding.cwe,
            "path": finding.path,
            "remediation": finding.remediation,
            "capability_scores": [s.model_dump(mode="json") for s in finding.capability_scores],
        },
    }
    location = _location(finding)
    if location is not None:
        result["locations"] = [location]
    return result


def _suppressed_result(finding) -> dict:
    """A finding cleared by a `trusted_boundaries` override, as a SARIF 2.1.0 suppressed result."""
    result = _result(finding)
    result["suppressions"] = [
        {
            "kind": "external",  # declared outside the source, in .agent-boundary-scan.yml
            "justification": "trusted_boundaries override: " + ", ".join(finding.suppressed_by),
        }
    ]
    return result


def _location(finding) -> dict | None:
    if not finding.file:
        return None
    physical: dict = {"artifactLocation": {"uri": _uri(finding.file)}}
    if finding.line:
        physical["region"] = {"startLine": finding.line}
    return {"physicalLocation": physical}


def _uri(path: str) -> str:
    return path.replace("\\", "/")
