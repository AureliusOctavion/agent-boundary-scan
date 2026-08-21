"""Capability and source classification (Phase 3).

Assigns each node a capability (CODE_EXEC, FILE_WRITE, FILE_READ, NETWORK_EGRESS,
CREDENTIAL_ACCESS, AGENT_DELEGATION, READ_ONLY_QUERY) and a source category
(UNTRUSTED_EXTERNAL, USER_INPUT, TRUSTED_INTERNAL), plus a confidence level derived from
the signal hierarchy in DESIGN.md §2c (HIGH=AST, MEDIUM=MCP hint, LOW=keyword heuristic).
"""
