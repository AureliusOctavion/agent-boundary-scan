"""networkx graph construction (Phase 3).

Builds a networkx.DiGraph from classified IR nodes and edges. Node attributes carry
capability/source/confidence; edges represent calls, data flow, and delegation. This
graph is the shared substrate for trust-boundary detection and taint-path enumeration
(DESIGN.md §4).
"""
