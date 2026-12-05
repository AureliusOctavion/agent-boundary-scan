"""Unit tests for capability/source classification.

Derived from the taxonomy and signal hierarchy in DESIGN.md §2/§2c — asserting the *interpretation*
of evidence (call -> HIGH, hint -> MEDIUM, keyword -> LOW), multi-capability nodes, and the
source/sink predicates. Independent of how extraction produced the evidence.
"""

from agent_boundary_scan.graph.classify import classify_node, is_sink, is_source
from agent_boundary_scan.ir import (
    CallEvidence,
    Capability,
    Confidence,
    Node,
    NodeKind,
    Provenance,
    SourceCategory,
)


def _node(name="t", kind=NodeKind.TOOL, calls=None, hints=None, description=None):
    return Node(
        id=name,
        kind=kind,
        name=name,
        description=description,
        provenance=Provenance(origin="test"),
        detected_calls=calls or [],
        mcp_annotations=hints or {},
    )


def test_subprocess_call_is_high_confidence_code_exec():
    node = classify_node(_node(calls=[CallEvidence(qualified_name="subprocess.run")]))
    assert Capability.CODE_EXEC in node.capabilities
    assert node.confidence is Confidence.HIGH
    assert is_sink(node)


def test_open_write_vs_read_mode():
    write = classify_node(_node(calls=[CallEvidence(qualified_name="open", detail="mode=w")]))
    read = classify_node(_node(calls=[CallEvidence(qualified_name="open", detail="mode=r")]))
    assert Capability.FILE_WRITE in write.capabilities
    assert Capability.FILE_READ in read.capabilities
    assert Capability.FILE_WRITE not in read.capabilities


def test_multiple_capabilities_on_one_node():
    # Reads a secret AND posts it — the lethal-trifecta rule depends on capturing both.
    node = classify_node(
        _node(
            calls=[
                CallEvidence(qualified_name="os.getenv"),
                CallEvidence(qualified_name="requests.post"),
            ]
        )
    )
    assert Capability.CREDENTIAL_ACCESS in node.capabilities
    assert Capability.NETWORK_EGRESS in node.capabilities


def test_network_get_is_also_untrusted_source():
    node = classify_node(_node(calls=[CallEvidence(qualified_name="requests.get")]))
    assert Capability.NETWORK_EGRESS in node.capabilities
    assert node.source_category is SourceCategory.UNTRUSTED_EXTERNAL
    assert is_source(node)


def test_mcp_hints_are_medium_confidence():
    node = classify_node(_node(hints={"openWorldHint": True, "destructiveHint": True}))
    assert Capability.NETWORK_EGRESS in node.capabilities
    assert Capability.FILE_WRITE in node.capabilities
    assert node.source_category is SourceCategory.UNTRUSTED_EXTERNAL
    assert node.confidence is Confidence.MEDIUM


def test_keyword_only_is_low_confidence():
    node = classify_node(_node(name="delete_record", description="Delete a row from the database"))
    assert Capability.FILE_WRITE in node.capabilities
    assert node.confidence is Confidence.LOW


def test_call_evidence_beats_keyword_for_confidence():
    # A node whose name merely says "helper" but that actually calls subprocess -> HIGH, not LOW.
    node = classify_node(
        _node(name="helper", calls=[CallEvidence(qualified_name="os.system")])
    )
    assert node.confidence is Confidence.HIGH


def test_untrusted_external_beats_user_input_when_both_match():
    node = classify_node(_node(name="user_web_search", description="search the web for the user"))
    assert node.source_category is SourceCategory.UNTRUSTED_EXTERNAL


def test_unclassified_node_floors_to_read_only_query():
    node = classify_node(_node(name="get_status", description="return a static status string"))
    assert node.capabilities == [Capability.READ_ONLY_QUERY]
    assert node.source_category is SourceCategory.TRUSTED_INTERNAL
    assert not is_sink(node)
    assert not is_source(node)


def test_evidence_is_recorded_for_explainability():
    node = classify_node(_node(calls=[CallEvidence(qualified_name="subprocess.run")]))
    assert any("subprocess.run" in e for e in node.classification_evidence)


def test_known_dangerous_tool_class_is_classified():
    # A built-in tool class name is a MEDIUM-confidence capability signal.
    code = classify_node(_node(name="CodeInterpreterTool"))
    assert Capability.CODE_EXEC in code.capabilities
    assert code.confidence is Confidence.MEDIUM

    scraper = classify_node(_node(name="ScrapeWebsiteTool"))
    assert Capability.NETWORK_EGRESS in scraper.capabilities
    assert scraper.source_category is SourceCategory.UNTRUSTED_EXTERNAL


def test_snake_case_and_camel_case_names_match_keywords():
    snake = classify_node(_node(name="send_email_report"))
    camel = classify_node(_node(name="sendEmailReport"))
    assert Capability.NETWORK_EGRESS in snake.capabilities
    assert Capability.NETWORK_EGRESS in camel.capabilities


def test_substring_false_positives_are_avoided():
    # "input" must not trip FILE_WRITE via "put"; "publish" must not trip CODE_EXEC via "sh".
    user_input = classify_node(_node(name="user_input", description="raw user input text"))
    assert Capability.FILE_WRITE not in user_input.capabilities
    assert user_input.source_category is SourceCategory.USER_INPUT

    publish = classify_node(_node(name="publish_post", description="publish a blog post"))
    assert Capability.CODE_EXEC not in publish.capabilities
    assert Capability.NETWORK_EGRESS in publish.capabilities


# --- keyword vetoes: a word used in a known different sense must not trigger its capability ---


def test_git_checkout_is_not_a_purchase():
    n = classify_node(_node("git_checkout", description="Switches branches or restores files"))
    assert Capability.EXTERNAL_ACTION not in n.capabilities


def test_commerce_checkout_is_still_an_external_action():
    n = classify_node(_node("checkout_cart", description="Complete the order and pay"))
    assert Capability.EXTERNAL_ACTION in n.capabilities


def test_veto_does_not_mask_a_genuine_later_keyword():
    # "checkout" is vetoed by "git", but "refund" is a real EXTERNAL_ACTION word in the same text.
    n = classify_node(_node("git_checkout_and_refund", description="refund the customer"))
    assert Capability.EXTERNAL_ACTION in n.capabilities
