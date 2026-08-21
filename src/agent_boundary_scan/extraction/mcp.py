"""MCP server manifest parser (Phase 2).

Reads MCP tool schemas (name, description, input/output schema, annotation hints such as
readOnlyHint / destructiveHint / openWorldHint) and emits IR nodes. Annotation hints are
server-supplied claims and are treated as untrusted per the MCP spec (DESIGN.md §2c).
"""
