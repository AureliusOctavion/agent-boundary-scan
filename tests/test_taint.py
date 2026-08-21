"""Unit tests for taint path enumeration (DESIGN.md §4).

Built end-to-end from ExtractionResult -> build_graph -> detect_boundaries -> enumerate, so the
classification/graph/boundary wiring is exercised together, the way the pipeline will use it.
"""

from agent_boundary_scan.config import Config
from agent_boundary_scan.graph.builder import MCP_CLIENT_ID, build_graph
from agent_boundary_scan.ir import (
    CallEvidence,
    Capability,
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
)
from agent_boundary_scan.rules.boundaries import detect_boundaries
from agent_boundary_scan.rules.taint import enumerate_taint_paths


def _node(node_id, calls=None, name=None, hints=None, has_rejection=False, origin="langgraph",
          kind=NodeKind.AGENT):
    return Node(
        id=node_id,
        kind=kind,
        name=name or node_id,
        provenance=Provenance(origin=origin),
        detected_calls=[CallEvidence(qualified_name=c) for c in (calls or [])],
        mcp_annotations=hints or {},
        has_rejection=has_rejection,
    )


def _analyze(result, config=None):
    graph = build_graph(result)
    boundaries = detect_boundaries(graph, config or Config())
    return enumerate_taint_paths(graph, boundaries)


def test_unmitigated_source_to_sink_path():
    result = ExtractionResult(
        nodes=[
            _node("web_search", name="web_search"),  # UNTRUSTED_EXTERNAL source
            _node("run_shell", calls=["subprocess.run"], name="run_shell"),  # CODE_EXEC sink
        ],
        edges=[Edge(source="web_search", target="run_shell", kind=EdgeKind.CALL)],
    )
    analysis = _analyze(result)
    unmit = analysis.unmitigated
    assert any(p.source_id == "web_search" and p.sink_id == "run_shell" for p in unmit)
    hit = next(p for p in unmit if p.sink_id == "run_shell")
    assert Capability.CODE_EXEC in hit.sink_capabilities
    assert hit.boundary is None


def test_path_through_validator_is_mitigated():
    result = ExtractionResult(
        nodes=[
            _node("web_search", name="web_search"),
            _node("gate", calls=["re.fullmatch"], has_rejection=True, name="gate"),
            _node("run_shell", calls=["subprocess.run"], name="run_shell"),
        ],
        edges=[
            Edge(source="web_search", target="gate", kind=EdgeKind.CALL),
            Edge(source="gate", target="run_shell", kind=EdgeKind.CALL),
        ],
    )
    analysis = _analyze(result)
    assert analysis.unmitigated == []
    mit = analysis.mitigated
    assert mit and mit[0].boundary is not None
    assert mit[0].boundary.kind == "deterministic_validator"


def test_user_override_mitigates_path():
    result = ExtractionResult(
        nodes=[
            _node("web_search", name="web_search"),
            _node("custom_check", name="custom_check"),
            _node("run_shell", calls=["subprocess.run"], name="run_shell"),
        ],
        edges=[
            Edge(source="web_search", target="custom_check", kind=EdgeKind.CALL),
            Edge(source="custom_check", target="run_shell", kind=EdgeKind.CALL),
        ],
    )
    # Without the override the middle node is not a recognized boundary -> path is unmitigated.
    assert _analyze(result).unmitigated
    # With the override it is trusted.
    analysis = _analyze(result, Config(trusted_boundaries=["custom_check"]))
    assert analysis.unmitigated == []


def test_single_node_that_is_both_source_and_sink():
    # A tool that fetches untrusted content AND executes it — the one-node confused deputy.
    result = ExtractionResult(
        nodes=[_node("fetch_and_exec", calls=["requests.get", "subprocess.run"], name="fx")]
    )
    analysis = _analyze(result)
    self_paths = [p for p in analysis.paths if p.path == ["fetch_and_exec"]]
    assert self_paths and not self_paths[0].mitigated


def test_mcp_hub_yields_untrusted_tool_to_sink_path():
    result = ExtractionResult(
        nodes=[
            _node("web_fetch", hints={"openWorldHint": True}, origin="mcp", kind=NodeKind.TOOL),
            _node("send_email", name="send_email", origin="mcp", kind=NodeKind.TOOL),
        ]
    )
    analysis = _analyze(result)
    # untrusted web_fetch -> mcp client hub -> send_email, with no boundary.
    thru_hub = [
        p for p in analysis.unmitigated
        if p.source_id == "web_fetch" and p.sink_id == "send_email" and MCP_CLIENT_ID in p.path
    ]
    assert thru_hub


def test_enumeration_truncation_is_flagged():
    result = ExtractionResult(
        nodes=[
            _node("web_search", name="web_search"),
            _node("a", name="a"),
            _node("run_shell", calls=["subprocess.run"], name="run_shell"),
        ],
        edges=[
            Edge(source="web_search", target="run_shell", kind=EdgeKind.CALL),
            Edge(source="web_search", target="a", kind=EdgeKind.CALL),
            Edge(source="a", target="run_shell", kind=EdgeKind.CALL),
        ],
    )
    graph = build_graph(result)
    analysis = enumerate_taint_paths(graph, {}, max_total_paths=1)
    assert analysis.truncated
    assert analysis.notes
