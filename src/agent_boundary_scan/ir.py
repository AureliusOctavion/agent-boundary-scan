"""Normalized intermediate representation shared across stages (Phase 2).

Pydantic models for the framework-agnostic node/edge IR that the extraction stage emits and
every later stage consumes: nodes (agents/tools) with capability, source category, and
confidence; edges (call / data-flow / delegation). Defined here so extraction, graph, and
rules all depend on one schema rather than passing around ad-hoc dicts (DESIGN.md §2, §4).
"""
