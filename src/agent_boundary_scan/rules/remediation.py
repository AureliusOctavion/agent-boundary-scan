"""Remediation advice attached to findings (DESIGN.md §6a).

Every finding says what is wrong; this says what to change. Advice is deterministic static text
chosen by rule and by the sink's worst capability, and it only recommends controls the scanner
itself accepts as a trust boundary (DESIGN.md §3) -- so following it actually clears the finding.
It never claims a fix is sufficient: it names the control, the reviewer decides if it fits.
"""

from __future__ import annotations

from agent_boundary_scan.ir import CAPABILITY_DANGER_ORDER, Capability, Language

# What gate to put in front of a sink that untrusted data can reach (rules 1 and 4). Ordered
# strongest-first: remove the capability, contain it, or validate deterministically. Human
# approval comes last: prompts are easy to rubber-stamp and only count if someone reads them.
_APPROVAL = (
    "as a last resort, require human approval (e.g. LangGraph interrupt_before=[node]), "
    "which only helps if someone actually reads each call"
)

_GATE = {
    Capability.CODE_EXEC: (
        "remove it from agents that read untrusted content if it does not need model-chosen "
        "commands; otherwise run it in a sandbox and restrict it to an allowlist of commands "
        f"with a check that rejects anything else; {_APPROVAL}"
    ),
    Capability.CREDENTIAL_ACCESS: (
        "remove it from agents that read untrusted content, and never return secrets into the "
        f"model context; {_APPROVAL}"
    ),
    Capability.EXTERNAL_ACTION: (
        "validate its arguments deterministically (a schema/range check that rejects) and limit "
        f"what it can change (amount caps, fixed recipients); {_APPROVAL}"
    ),
    Capability.FILE_WRITE: (
        "confine writes to an allowlisted directory with a deterministic path check that "
        "rejects on failure (resolve the path, then verify it is inside the allowed root); "
        f"{_APPROVAL}"
    ),
    Capability.NETWORK_EGRESS: (
        "validate the destination against an allowlist with a check that rejects (not cleans), "
        f"and block private and metadata address ranges; {_APPROVAL}"
    ),
    Capability.AGENT_DELEGATION: (
        "make sure the delegate has no more privilege than the caller, and validate which agent "
        f"can be targeted against a fixed allowlist; {_APPROVAL}"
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
        "raises on invalid input, and cap what the call can change (amounts, recipients)"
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

# JavaScript differs where the Python advice names a Python API, or a control the scanner does not
# recognize in JavaScript. Capabilities not listed here use the language-neutral text above.
_JS_GATE = {
    Capability.CODE_EXEC: (
        "remove it from agents that read untrusted content if it does not need model-chosen "
        "commands; otherwise run it in a sandbox and restrict it to an allowlist of commands "
        "(z.enum in the input schema, or ALLOWED.includes(command) with a throw)"
    ),
    Capability.CREDENTIAL_ACCESS: (
        "remove it from agents that read untrusted content, and never return secrets into the "
        "model context"
    ),
    Capability.EXTERNAL_ACTION: (
        "constrain every argument in the input schema (z.enum, z.literal, anchored .regex()) and "
        "limit what it can change (amount caps, fixed recipients)"
    ),
    Capability.FILE_WRITE: (
        "confine writes to an allowlist of paths or file names (z.enum, or ALLOWED.has(name) with "
        "a throw)"
    ),
    Capability.NETWORK_EGRESS: (
        "validate the destination against an allowlist and throw on anything else (z.enum, or "
        "ALLOWED_HOSTS.has(url.hostname) with a throw), and block private and metadata address "
        "ranges"
    ),
    Capability.AGENT_DELEGATION: (
        "validate which agent can be targeted against a fixed allowlist (z.enum)"
    ),
    Capability.FILE_READ: (
        "confine reads to an allowlist of paths or file names (z.enum, or ALLOWED.has(name) with "
        "a throw)"
    ),
}
_JS_INJECTION = {
    Capability.CODE_EXEC: (
        "do not build a shell string from the argument: use execFile or spawn with an argument "
        "array and no shell, restrict to an allowlist (z.enum) and reject anything else"
    ),
    Capability.EXTERNAL_ACTION: (
        "constrain the argument in the input schema (z.enum, z.literal, anchored .regex()) and "
        "cap what the call can change (amounts, recipients)"
    ),
    Capability.NETWORK_EGRESS: (
        "parse the URL and check url.hostname against an allowlist (ALLOWED_HOSTS.has(...), throw "
        "on mismatch); block private, loopback and cloud-metadata addresses to prevent SSRF"
    ),
}

_OVERRIDE = (
    " If a boundary already exists that the scanner cannot recognize, list it under "
    "trusted_boundaries in .agent-boundary-scan.yml."
)


def _worst(capabilities) -> Capability | None:
    present = set(capabilities)
    return next((c for c in CAPABILITY_DANGER_ORDER if c in present), None)


def _gate(cap, language: Language) -> str:
    if language is Language.JAVASCRIPT and cap in _JS_GATE:
        return _JS_GATE[cap]
    return _GATE.get(cap, "put a trust boundary in front of it")


def confused_deputy(capabilities, sink_name: str, language: Language = Language.PYTHON) -> str:
    gate = _gate(_worst(capabilities), language)
    return f"Put a trust boundary in front of '{sink_name}': {gate}." + _OVERRIDE


def guardrail_only(
    capabilities, sink_name: str, guard_name: str, language: Language = Language.PYTHON
) -> str:
    gate = _gate(_worst(capabilities), language)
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
        "or restrict egress to a fixed allowlist of destinations."
    )


def cyclic_delegation() -> str:
    return (
        "Break the cycle, or bound it: give each hop equal or fewer privileges than the caller "
        "and cap recursion depth so a delegation cannot re-enter a privileged agent."
    )


def tool_injection(injectable, language: Language = Language.PYTHON) -> str:
    cap = _worst(injectable)
    fix = _INJECTION.get(cap, "validate the argument with a deterministic check that rejects")
    if language is Language.JAVASCRIPT:
        fix = _JS_INJECTION.get(cap, fix)
    return f"In the tool body, {fix}."
