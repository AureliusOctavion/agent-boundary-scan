"""Tests for intra-tool taint / the tool-injection rule (the VIPER-MCP axis).

Value-level: a TOOL whose own input parameter flows to a dangerous sink is directly injectable.
Constant and sanitized arguments must NOT be flagged; a validating tool must NOT be flagged.
"""

import ast

from agent_boundary_scan.config import Config
from agent_boundary_scan.extraction.common import _param_tainted_calls
from agent_boundary_scan.graph.builder import build_graph
from agent_boundary_scan.graph.classify import classify_node
from agent_boundary_scan.ir import (
    CallEvidence,
    Capability,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
)
from agent_boundary_scan.rules.boundaries import detect_boundaries
from agent_boundary_scan.rules.engine import run_rules
from agent_boundary_scan.rules.taint import enumerate_taint_paths


def _funcdef(src):
    return next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef))


def _tainted_call_names(src):
    fn = _funcdef(src)
    tainted_ids = _param_tainted_calls(fn)
    return {
        n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "?")
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and id(n) in tainted_ids
    }


# --- the taint engine ---


def test_param_flows_through_assignment():
    names = _tainted_call_names("def run(cmd):\n x = cmd\n subprocess.run(x)\n")
    assert "run" in names


def test_constant_argument_is_not_tainted():
    names = _tainted_call_names("def run(cmd):\n subprocess.run(['git','status'])\n")
    assert "run" not in names


def test_sanitized_argument_is_not_tainted():
    names = _tainted_call_names("def run(cmd):\n import shlex\n subprocess.run(shlex.quote(cmd))\n")
    assert "run" not in names


def test_fstring_interpolation_is_tainted():
    names = _tainted_call_names('def fetch(q):\n requests.get(f"http://x/{q}")\n')
    assert "get" in names


# --- classification: injectable is TOOL-only ---


def _tool(calls):
    return classify_node(
        Node(
            id="t",
            kind=NodeKind.TOOL,
            name="t",
            provenance=Provenance(origin="test"),
            detected_calls=calls,
        )
    )


def test_injectable_capability_from_tainted_call():
    node = _tool([CallEvidence(qualified_name="subprocess.run", tainted=True)])
    assert Capability.CODE_EXEC in node.injectable


def test_untainted_dangerous_call_is_not_injectable():
    node = _tool([CallEvidence(qualified_name="subprocess.run", tainted=False)])
    assert node.injectable == []
    # It still HAS the capability, it just is not reached by the tool's own input.
    assert Capability.CODE_EXEC in node.capabilities


def test_agent_node_is_never_injectable():
    node = classify_node(
        Node(
            id="a",
            kind=NodeKind.AGENT,
            name="a",
            provenance=Provenance(origin="test"),
            detected_calls=[CallEvidence(qualified_name="subprocess.run", tainted=True)],
        )
    )
    assert node.injectable == []


# --- the rule end-to-end ---


def _findings(result, config=None):
    graph = build_graph(result)
    boundaries = detect_boundaries(graph, config or Config())
    taint = enumerate_taint_paths(graph, boundaries)
    return run_rules(graph, taint, boundaries)


def _node(node_id, calls, kind=NodeKind.TOOL, has_rejection=False):
    return Node(
        id=node_id,
        kind=kind,
        name=node_id,
        provenance=Provenance(origin="test"),
        detected_calls=calls,
        has_rejection=has_rejection,
    )


def test_tool_injection_rule_fires():
    result = ExtractionResult(
        nodes=[_node("run", [CallEvidence(qualified_name="subprocess.run", tainted=True)])]
    )
    findings = [f for f in _findings(result) if f.rule_id == "tool-injection"]
    assert len(findings) == 1
    assert findings[0].cwe == "CWE-78"
    assert findings[0].sink_id == "run"


def test_validating_tool_is_not_flagged_injectable():
    # A tool that is a trust boundary (validates its input) must not be reported as injectable.
    node = _node(
        "gate",
        [
            CallEvidence(qualified_name="re.fullmatch", tainted=True),
            CallEvidence(qualified_name="subprocess.run", tainted=True),
        ],
        has_rejection=True,
    )
    result = ExtractionResult(nodes=[node])
    findings = [f for f in _findings(result) if f.rule_id == "tool-injection"]
    assert findings == []
