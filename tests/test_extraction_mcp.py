"""Unit tests for the MCP manifest parser.

Tests are derived from the input contract in extraction/mcp.py (accepted shapes, annotation
hint recording, robustness to individual bad entries) — not from the implementation internals.
"""

import json

import pytest

from agent_boundary_scan.extraction import parse_mcp_manifest
from agent_boundary_scan.ir import NodeKind


def _write(tmp_path, obj):
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def test_parses_tools_object_shape(tmp_path):
    manifest = {
        "tools": [
            {
                "name": "run_shell",
                "description": "Run a shell command",
                "inputSchema": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                "annotations": {"destructiveHint": True, "openWorldHint": True},
            },
            {"name": "get_profile", "description": "Read a user profile"},
        ]
    }
    result = parse_mcp_manifest(_write(tmp_path, manifest))

    assert [n.id for n in result.nodes] == ["run_shell", "get_profile"]
    assert all(n.kind is NodeKind.TOOL for n in result.nodes)
    assert result.unresolved == []

    run_shell = result.nodes[0]
    assert run_shell.mcp_annotations == {"destructiveHint": True, "openWorldHint": True}
    assert run_shell.input_schema is not None
    # No capability is assigned during extraction — that is Phase 3's job.
    assert run_shell.capabilities == []
    assert run_shell.source_category is None


def test_parses_bare_array_shape(tmp_path):
    tools = [{"name": "a", "inputSchema": {"type": "object"}}, {"name": "b"}]
    result = parse_mcp_manifest(_write(tmp_path, tools))
    assert [n.id for n in result.nodes] == ["a", "b"]


def test_tool_catalog_without_schemas_is_rejected(tmp_path):
    # A framework tool CATALOG (name + description, no inputSchema/annotations) is not a manifest.
    catalog = {"tools": [
        {"name": "ScrapeTool", "description": "scrape", "env_vars": ["KEY"]},
        {"name": "ExecTool", "description": "run code", "package_dependencies": ["daytona"]},
    ]}
    with pytest.raises(ValueError, match="does not look like an MCP manifest"):
        parse_mcp_manifest(_write(tmp_path, catalog))


def test_only_known_annotation_hints_are_recorded(tmp_path):
    manifest = {
        "tools": [
            {
                "name": "t",
                "annotations": {
                    "readOnlyHint": True,
                    "title": "Human Title",  # not a hint -> ignored
                    "destructiveHint": "yes",  # non-bool -> ignored
                },
            }
        ]
    }
    result = parse_mcp_manifest(_write(tmp_path, manifest))
    assert result.nodes[0].mcp_annotations == {"readOnlyHint": True}


def test_tool_missing_name_is_unresolved_not_dropped_silently(tmp_path):
    manifest = {"tools": [{"description": "no name"}, {"name": "ok", "inputSchema": {}}]}
    result = parse_mcp_manifest(_write(tmp_path, manifest))
    assert [n.id for n in result.nodes] == ["ok"]
    assert [u.kind for u in result.unresolved] == ["tool_missing_name"]


def test_duplicate_tool_name_keeps_first_and_flags(tmp_path):
    manifest = {"tools": [{"name": "dup", "inputSchema": {}}, {"name": "dup"}]}
    result = parse_mcp_manifest(_write(tmp_path, manifest))
    assert [n.id for n in result.nodes] == ["dup"]
    assert [u.kind for u in result.unresolved] == ["duplicate_tool_name"]


def test_empty_tools_is_valid_and_empty(tmp_path):
    result = parse_mcp_manifest(_write(tmp_path, {"tools": []}))
    assert result.nodes == []
    assert result.unresolved == []


def test_invalid_json_raises_valueerror(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        parse_mcp_manifest(p)


def test_unsupported_shape_raises_valueerror(tmp_path):
    with pytest.raises(ValueError, match="must be a JSON object"):
        parse_mcp_manifest(_write(tmp_path, {"not_tools": 1}))
