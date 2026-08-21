"""Rules stage: trust-boundary detection, taint-path analysis, detection rules, scoring.

engine.py detects trust-boundary nodes (DESIGN.md §3), enumerates unmitigated
source->sink paths, and applies the four v1 detection rules (DESIGN.md §5). scoring.py
assigns severity and confidence on separate axes (DESIGN.md §6).
"""
