"""MCP server manifest parser.

Reads a JSON file of MCP tool definitions and emits IR TOOL nodes carrying raw evidence
(annotation hints, input/output schema, name, description). No capabilities are assigned here —
classification is Phase 3.

Accepted input shapes (DESIGN.md, Phase 2 decision 1):
  - a JSON object with a "tools" array: {"tools": [Tool, ...]}  (shape of a tools/list response)
  - a bare JSON array of tools: [Tool, ...]

A "Tool" follows the MCP spec type: name (str, required), description (str, optional),
inputSchema / outputSchema (JSON Schema objects, optional), annotations (optional object with
readOnlyHint / destructiveHint / idempotentHint / openWorldHint booleans). Per the MCP spec,
annotation hints are server-supplied claims and are treated as untrusted downstream (DESIGN.md
§2c) — here we only record them.

Out of scope for v1: server launch-configs (command/args). We analyze declared schemas, not
servers we would have to execute.
"""

from __future__ import annotations

import json
from pathlib import Path

from agent_boundary_scan.ir import (
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
    Unresolved,
)

# The four MCP tool annotation hints (spec rev. 2025-03-26). Only these keys are recorded; any
# other annotation fields (e.g. a human-facing `title`) are ignored for classification purposes.
_KNOWN_HINTS = frozenset(
    {"readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"}
)


def parse_mcp_manifest(path: str | Path) -> ExtractionResult:
    """Parse an MCP manifest file into an ExtractionResult.

    Raises ValueError if the file is not valid JSON or is not a supported manifest shape. An
    individual malformed/duplicate tool does not abort the scan — it is recorded in `unresolved`
    so one bad entry can't silently drop analysis of the rest.
    """
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{p}: invalid JSON: {exc}") from exc

    tools = _tool_entries(raw, p)
    result = ExtractionResult()
    seen: set[str] = set()

    for entry in tools:
        if not isinstance(entry, dict):
            result.unresolved.append(
                Unresolved(kind="malformed_tool", detail=repr(entry)[:100], file=str(p))
            )
            continue

        name = entry.get("name")
        if not isinstance(name, str) or not name:
            result.unresolved.append(
                Unresolved(kind="tool_missing_name", detail=repr(entry)[:100], file=str(p))
            )
            continue

        if name in seen:
            # Colliding ids would corrupt the graph; keep the first, surface the rest.
            result.unresolved.append(
                Unresolved(kind="duplicate_tool_name", detail=name, file=str(p))
            )
            continue
        seen.add(name)

        annotations = entry.get("annotations")
        hints: dict[str, bool] = {}
        if isinstance(annotations, dict):
            hints = {
                k: v
                for k, v in annotations.items()
                if k in _KNOWN_HINTS and isinstance(v, bool)
            }

        description = entry.get("description")
        result.nodes.append(
            Node(
                id=name,
                kind=NodeKind.TOOL,
                name=name,
                description=description if isinstance(description, str) else None,
                provenance=Provenance(origin="mcp", file=str(p)),
                mcp_annotations=hints,
                input_schema=_as_object(entry.get("inputSchema")),
                output_schema=_as_object(entry.get("outputSchema")),
            )
        )

    return result


def _tool_entries(raw: object, p: Path) -> list:
    """Normalize the two accepted manifest shapes to a list of tool entries."""
    if isinstance(raw, dict) and isinstance(raw.get("tools"), list):
        return raw["tools"]
    if isinstance(raw, list):
        return raw
    raise ValueError(
        f"{p}: MCP manifest must be a JSON object with a 'tools' array, or a JSON array of tools"
    )


def _as_object(value: object) -> dict | None:
    return value if isinstance(value, dict) else None
