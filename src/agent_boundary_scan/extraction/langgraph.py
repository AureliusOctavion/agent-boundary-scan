"""LangGraph source parser (Phase 2).

AST-walks Python source for statically-visible graph construction calls
(StateGraph, add_node, add_edge, add_conditional_edges, ToolNode) and node function
bodies, emitting IR nodes and edges. AST detection of dangerous calls in node bodies is
the HIGH-confidence classification signal (DESIGN.md §2c).
"""
