"""Remediation advice attached to findings (DESIGN.md §6a).

Every finding says what is wrong; this says what to change. Advice is deterministic static text
chosen by rule and by the sink's worst capability, and it only recommends controls the scanner
itself accepts as a trust boundary (DESIGN.md §3) -- so following it actually clears the finding.
It never claims a fix is sufficient: it names the control, the reviewer decides if it fits.
"""

from __future__ import annotations

from agent_boundary_scan.ir import Capability

# Worst-first. Mirrors how dangerous each capability is when reached by untrusted data.
_PRIORITY = (
    Capability.CODE_EXEC,
    Capability.CREDENTIAL_ACCESS,
    Capability.EXTERNAL_ACTION,
    Capability.FILE_WRITE,
    Capability.NETWORK_EGRESS,
    Capability.AGENT_DELEGATION,
    Capability.FILE_READ,
)

# What gate to put in front of a sink that untrusted data can reach (rules 1 and 4).
_GATE = {
    Capability.CODE_EXEC: (
        "require human approval before each call (LangGraph interrupt_before=[node], or an "
        "approval step), and run it in a sandbox; if it does not need to run model-chosen "
        "commands, remove it from agents that read untrusted content"
    ),
    Capability.CREDENTIAL_ACCESS: (
        "remove it from agents that read untrusted content, or require human approval before "
        "each call; never return secrets into the model context"
    ),
    Capability.EXTERNAL_ACTION: (
        "require human approval before the action (LangGraph interrupt_before=[node]) and "
        "validate its arguments deterministically (schema/range checks that reject)"
    ),
    Capability.FILE_WRITE: (
        "confine writes to an allowlisted directory with a deterministic path check that "
        "rejects on failure (resolve the path, then verify it is inside the allowed root), or "
        "require human approval"
    ),
    Capability.NETWORK_EGRESS: (
        "validate the destination against an allowlist with a check that rejects (not cleans), "
        "block private and metadata address ranges, or require human approval for new "
        "destinations"
    ),
    Capability.AGENT_DELEGATION: (
        "make sure the delegate has no more privilege than the caller, and require human "
        "approval before delegating on untrusted input"
    ),
    Capability.FILE_READ: (
        "confine reads to an allowlisted directory with a deterministic path check that rejects "
        "on failure"
    ),
}

# How to fix the tool's own body when its input reaches a dangerous call (rule 5).
_INJECTION = {
    Capability.CODE_EXEC: (
        "do not build a shell string from the argument: pass an argv list with shell=False, "
        "restrict to an allowlist of permitted commands, and reject anything else"
    ),
    Capability.CREDENTIAL_ACCESS: (
        "do not let the argument choose which secret is read: use a fixed allowlist of keys and "
        "reject others"
    ),
    Capability.EXTERNAL_ACTION: (
        "validate the argument with a schema (e.g. a pydantic model with bounds/enums) that "
        "raises on invalid input, and require approval for state-changing calls"
    ),
    Capability.FILE_WRITE: (
        "resolve the path and verify it is inside an allowed root before writing; reject "
        "anything else (blocks ../ traversal and absolute paths)"
    ),
    Capability.NETWORK_EGRESS: (
        "parse the URL and check the host against an allowlist (reject on mismatch); block "
        "private, loopback and cloud-metadata addresses to prevent SSRF"
    ),
    Capability.AGENT_DELEGATION: (
        "validate which agent can be targeted against a fixed allowlist and reject others"
    ),
    Capability.FILE_READ: (
        "resolve the path and verify it is inside an allowed root before reading; reject "
        "anything else"
    ),
}

_OVERRIDE = (
    " If a boundary already exists that the scanner cannot recognize, list it under "
    "trusted_boundaries in .agent-boundary-scan.yml."
)


def _worst(capabilities) -> Capability | None:
    present = set(capabilities)
    return next((c for c in _PRIORITY if c in present), None)


def confused_deputy(capabilities, sink_name: str) -> str:
    cap = _worst(capabilities)
    gate = _GATE.get(cap, "put a trust boundary in front of it")
    return f"Put a trust boundary in front of '{sink_name}': {gate}." + _OVERRIDE


def guardrail_only(capabilities, sink_name: str, guard_name: str) -> str:
    cap = _worst(capabilities)
    gate = _GATE.get(cap, "put a trust boundary in front of it")
    return (
        f"'{guard_name}' is a prompt-based or sanitizing check, which an attacker can bypass. "
        f"Replace or back it with structural enforcement in front of '{sink_name}': {gate}."
        + _OVERRIDE
    )


def lethal_trifecta() -> str:
    return (
        "Remove one of the three legs: split the work so no single agent/subgraph both reads "
        "untrusted content and holds private data or external egress (e.g. a quarantined agent "
        "with no tools summarizes untrusted content, and a privileged agent never sees it raw), "
        "or require human approval before the egress step."
    )


def cyclic_delegation() -> str:
    return (
        "Break the cycle, or bound it: give each hop equal or fewer privileges than the caller, "
        "cap recursion depth, and require human approval before a delegation can re-enter a "
        "privileged agent."
    )


def tool_injection(injectable) -> str:
    cap = _worst(injectable)
    fix = _INJECTION.get(cap, "validate the argument with a deterministic check that rejects")
    return f"In the tool body, {fix}."
