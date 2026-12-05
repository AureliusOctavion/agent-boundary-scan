"""Severity and confidence scoring (DESIGN.md §6).

Two independent axes, never collapsed into one number:
  - **severity** = how bad a real finding would be, driven by the sink capability.
  - **confidence** = how sure we are of the evidence behind THAT severity: the weaker of the
    source signal and the evidence for the capability that sets the severity (D7). Findings keep
    a (severity, confidence) pair per capability so a guessed CRITICAL never hides, or borrows the
    certainty of, a known HIGH.

Guardrail-only findings (Rule 4) score one severity tier below the equivalent no-boundary case,
floored at MEDIUM: a prompt-based/sanitizer "control" helps a little, never enough to fully clear.

CWE mapping is informal per DESIGN.md §5 — LLM-agent patterns lack precise CWE numbers; these are
the nearest analogues, reported as approximate.
"""

from __future__ import annotations

from agent_boundary_scan.ir import Capability, Confidence, Severity

# Sink capability -> its no-boundary severity (DESIGN.md §6 table).
_SINK_SEVERITY: dict[Capability, Severity] = {
    Capability.CODE_EXEC: Severity.CRITICAL,
    Capability.CREDENTIAL_ACCESS: Severity.CRITICAL,
    Capability.FILE_WRITE: Severity.HIGH,
    Capability.NETWORK_EGRESS: Severity.HIGH,
    Capability.AGENT_DELEGATION: Severity.HIGH,
    Capability.EXTERNAL_ACTION: Severity.HIGH,
    Capability.FILE_READ: Severity.LOW,
    Capability.READ_ONLY_QUERY: Severity.LOW,
}

_SEVERITY_RANK = {Severity.LOW: 0, Severity.MEDIUM: 1, Severity.HIGH: 2, Severity.CRITICAL: 3}
_SEVERITY_BY_RANK = {rank: sev for sev, rank in _SEVERITY_RANK.items()}
# Worst-first ordering, shared by the console and JSON reporters for summary counts.
SEVERITY_DESCENDING = [Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM, Severity.LOW]
_CONFIDENCE_RANK = {Confidence.LOW: 0, Confidence.MEDIUM: 1, Confidence.HIGH: 2}

# Informal CWE analogues per rule (DESIGN.md §5).
CWE_BY_RULE: dict[str, str] = {
    "confused-deputy": "CWE-441",
    "cyclic-delegation": "CWE-441",
    "lethal-trifecta": "CWE-668",
    "guardrail-only": "CWE-863",
    "tool-injection": "CWE-77",  # improper neutralization; refined per-capability below
}

# tool-injection CWE by the injected sink capability (command injection / SSRF / path write).
CWE_BY_INJECTION_SINK: dict[Capability, str] = {
    Capability.CODE_EXEC: "CWE-78",  # OS command injection
    Capability.NETWORK_EGRESS: "CWE-918",  # server-side request forgery
    Capability.FILE_WRITE: "CWE-22",  # path traversal / unsafe file write
    Capability.CREDENTIAL_ACCESS: "CWE-200",  # exposure of sensitive information
    Capability.EXTERNAL_ACTION: "CWE-639",  # authorization bypass / unintended state change
}


def sink_severity(capabilities: list[Capability]) -> Severity:
    """Highest-severity tier among a sink's capabilities (LOW if it holds nothing dangerous)."""
    best = Severity.LOW
    for cap in capabilities:
        sev = _SINK_SEVERITY.get(cap, Severity.LOW)
        if _SEVERITY_RANK[sev] > _SEVERITY_RANK[best]:
            best = sev
    return best


def guardrail_severity(base: Severity) -> Severity:
    """One tier below `base`, floored at MEDIUM (a bypassable control helps a bit, not enough)."""
    lowered_rank = max(_SEVERITY_RANK[base] - 1, _SEVERITY_RANK[Severity.MEDIUM])
    return _SEVERITY_BY_RANK[lowered_rank]


def min_confidence(confidences: list[Confidence | None]) -> Confidence:
    """Weakest-link confidence over path nodes (a missing/None classification counts as LOW)."""
    best: Confidence | None = None
    for conf in confidences:
        effective = conf if conf is not None else Confidence.LOW
        if best is None or _CONFIDENCE_RANK[effective] < _CONFIDENCE_RANK[best]:
            best = effective
    return best if best is not None else Confidence.LOW


def severity_rank(severity: Severity) -> int:
    return _SEVERITY_RANK[severity]


def confidence_rank(confidence: Confidence) -> int:
    return _CONFIDENCE_RANK[confidence]
