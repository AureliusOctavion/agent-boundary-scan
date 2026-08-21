"""Graph stage: classify nodes and build the directed graph.

classify.py applies the capability + source taxonomy (DESIGN.md §2) to each IR node.
builder.py assembles a networkx.DiGraph whose nodes carry classification metadata and
whose edges represent calls / data flow / delegation (DESIGN.md §4).
"""
