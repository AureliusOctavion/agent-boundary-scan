"""Unit tests for trust-boundary detection (DESIGN.md §3).

The negative cases matter most: a sanitizer must NOT be a boundary, and a check-only op must not
count without a rejection path — those are exactly the confusions that would hide a real finding.
"""

from agent_boundary_scan.ir import CallEvidence, Node, NodeKind, Provenance
from agent_boundary_scan.rules.boundaries import classify_boundary


def _node(node_id="n", calls=None, has_rejection=False, has_allowlist_check=False, name=None):
    return Node(
        id=node_id,
        kind=NodeKind.AGENT,
        name=name or node_id,
        provenance=Provenance(origin="test"),
        detected_calls=[CallEvidence(qualified_name=c) for c in (calls or [])],
        has_rejection=has_rejection,
        has_allowlist_check=has_allowlist_check,
    )


def test_user_override_by_id():
    info = classify_boundary(_node(node_id="approve"), overrides={"approve"})
    assert info is not None and info.kind == "user_override"


def test_user_override_by_name():
    info = classify_boundary(_node(node_id="n1", name="my_validator"), overrides={"my_validator"})
    assert info is not None and info.kind == "user_override"


def test_interrupt_is_human_in_the_loop():
    info = classify_boundary(_node(calls=["interrupt"]), overrides=set())
    assert info is not None and info.kind == "human_in_the_loop"


def test_pydantic_validation_is_boundary_without_explicit_raise():
    # model_validate raises intrinsically -> self-rejecting, no separate raise needed.
    info = classify_boundary(_node(calls=["payload.model_validate"]), overrides=set())
    assert info is not None and info.kind == "deterministic_validator"


def test_regex_check_needs_rejection_path():
    with_raise = classify_boundary(
        _node(calls=["re.fullmatch"], has_rejection=True), overrides=set()
    )
    without_raise = classify_boundary(
        _node(calls=["re.fullmatch"], has_rejection=False), overrides=set()
    )
    assert with_raise is not None and with_raise.kind == "deterministic_validator"
    assert without_raise is None  # a check whose result is ignored gates nothing


def test_allowlist_membership_with_rejection_is_boundary():
    info = classify_boundary(_node(has_allowlist_check=True, has_rejection=True), overrides=set())
    assert info is not None and info.kind == "deterministic_validator"


def test_sanitizer_is_not_a_boundary():
    # re.sub cleans but does not reject; even with an unrelated raise it is not a validator.
    assert classify_boundary(_node(calls=["re.sub"]), overrides=set()) is None
    assert classify_boundary(_node(calls=["re.sub"], has_rejection=True), overrides=set()) is None


def test_plain_node_is_not_a_boundary():
    assert classify_boundary(_node(calls=["requests.post"]), overrides=set()) is None
