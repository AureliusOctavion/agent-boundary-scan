"""Trust-boundary detection (DESIGN.md §3).

A node is a trust boundary if a source->sink path crossing it can be considered mitigated. Three
kinds are recognized, in priority order:

  1. user_override        - node id/name listed in .agent-boundary-scan.yml (the user asserts it)
  2. human_in_the_loop    - body calls interrupt() (LangGraph's explicit human-pause primitive), a
                            declared approval point, or (D30) every dispatch of a hand-rolled
                            loop's tool sits behind an `input()` confirmation
  3. deterministic_validator - a structural check with a rejection path

For (3), validation operations split by whether they reject on their own:
  - SELF-REJECTING (raise intrinsically on invalid input): pydantic .model_validate*/.parse_*,
    jsonschema.validate, a generic .validate(). These count as a boundary by themselves.
  - CHECK-ONLY (return a truthy/None result you must act on): re.fullmatch / re.match. These count
    ONLY when the body also has a rejection path (raise/assert), since a check whose result is
    ignored gates nothing.
  - ALLOWLIST GUARDS (`if x not in ALLOWED: raise`, recognized by the extractors, D15/D16): count
    only if no tainted input still reaches one of the tool's dangerous calls (D18), because a guard
    clears only the value it checks.

Deliberately NOT boundaries: sanitizers (re.sub, .strip, .replace, bleach) that transform without
rejecting, and any LLM "please check this" call (prompt-based, non-deterministic — Rule 4's target).

Error direction (DESIGN.md §3): detection is conservative. An unrecognized real validator is missed,
producing a false-positive finding the user clears via override — the safe direction, versus
over-detecting a boundary and hiding a real vulnerability. Findings cleared by a user override are
reported as suppressed (pipeline.py), so every override stays auditable.
"""

from __future__ import annotations

import networkx as nx
from pydantic import BaseModel

from agent_boundary_scan.config import Config
from agent_boundary_scan.graph.builder import get_node
from agent_boundary_scan.ir import Language, Node

# Self-rejecting validation calls (raise on invalid input by themselves).
_SELF_REJECTING_PREFIXES = ("jsonschema.validate",)
_SELF_REJECTING_SUFFIXES = (
    ".model_validate",
    ".model_validate_json",
    ".parse_obj",
    ".parse_raw",
    ".validate",
)
# Check-only validation calls (return a result; only a gate if paired with a rejection path).
_CHECK_ONLY_PREFIXES = ("re.fullmatch", "re.match")


class BoundaryInfo(BaseModel):
    node_id: str
    kind: str  # user_override | human_in_the_loop | deterministic_validator
    reason: str


def detect_boundaries(graph: nx.DiGraph, config: Config) -> dict[str, BoundaryInfo]:
    """Return {node_id -> BoundaryInfo} for every node classified as a trust boundary."""
    overrides = set(config.trusted_boundaries)
    result: dict[str, BoundaryInfo] = {}
    for node_id in graph.nodes:
        info = classify_boundary(get_node(graph, node_id), overrides)
        if info is not None:
            result[node_id] = info
    return result


def classify_boundary(node: Node, overrides: set[str]) -> BoundaryInfo | None:
    if node.id in overrides or node.name in overrides:
        return BoundaryInfo(
            node_id=node.id, kind="user_override", reason="boundary trusted via user override"
        )

    # The call-name checks below are Python APIs. In JavaScript a `.validate()` or `.interrupt()`
    # method proves nothing (ajv's validate returns a boolean), so only flags set by the extractor
    # count there; treating the name as a gate would hide real paths.
    python = node.language is Language.PYTHON

    if python and _has_interrupt(node):
        return BoundaryInfo(
            node_id=node.id, kind="human_in_the_loop", reason="human-in-the-loop: interrupt() call"
        )

    if node.is_interrupt_point:
        return BoundaryInfo(
            node_id=node.id,
            kind="human_in_the_loop",
            reason="human-in-the-loop: compile(interrupt_before/after=[...])",
        )

    if node.confirmed_by_input:
        return BoundaryInfo(
            node_id=node.id,
            kind="human_in_the_loop",
            reason="human-in-the-loop: input() confirmation before the tool is dispatched",
        )

    if node.has_sdk_guardrail:
        # A declared OpenAI Agents SDK guardrail (input/output/tool). Trusted as a boundary the way
        # a config override is — the developer added it intentionally — though its sufficiency is
        # not verified (it could be LLM-based; DESIGN.md §3/§7).
        return BoundaryInfo(
            node_id=node.id,
            kind="sdk_guardrail",
            reason="SDK guardrail attached (trusted as declared, not verified)",
        )

    self_rejecting = (
        _match_call(node, _SELF_REJECTING_PREFIXES, _SELF_REJECTING_SUFFIXES) if python else None
    )
    if self_rejecting is not None:
        return BoundaryInfo(
            node_id=node.id,
            kind="deterministic_validator",
            reason=f"deterministic validator: schema/model validation ({self_rejecting})",
        )

    check_only = _match_call(node, _CHECK_ONLY_PREFIXES, ()) if python else None
    if check_only is not None and node.has_rejection:
        return BoundaryInfo(
            node_id=node.id,
            kind="deterministic_validator",
            reason=f"deterministic validator: {check_only} + rejection path",
        )

    # D18: a guard clears only what it checks. If the tool's own input still reaches a dangerous
    # call (an unguarded parameter, or one checked only in a helper or after use), the tool is not
    # a boundary, whatever else it validates.
    if node.has_allowlist_check and node.has_rejection and not node.injectable:
        return BoundaryInfo(
            node_id=node.id,
            kind="deterministic_validator",
            reason="deterministic validator: allowlist membership check + rejection path",
        )

    return None


def _has_interrupt(node: Node) -> bool:
    return any(
        c.qualified_name == "interrupt" or c.qualified_name.endswith(".interrupt")
        for c in node.detected_calls
    )


def _match_call(node: Node, prefixes: tuple[str, ...], suffixes: tuple[str, ...]) -> str | None:
    for call in node.detected_calls:
        name = call.qualified_name
        if prefixes and name.startswith(prefixes):
            return name
        if suffixes and name.endswith(suffixes):
            return name
    return None
