"""Severity and confidence scoring (Phase 5).

Severity is a deterministic tiering over the sink capability and boundary state; confidence
is the weakest-link minimum over the classification signals on the path. The two are kept as
separate axes and never collapsed into one number (DESIGN.md §6).
"""
