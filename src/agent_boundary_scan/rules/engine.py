"""Trust-boundary detection, taint-path enumeration, and detection rules (Phase 4 + 5).

Trust boundaries (DESIGN.md §3): human-in-the-loop confirmation, deterministic code-based
validator, or a node named in the .agent-boundary-scan.yml override file. Taint analysis
enumerates simple paths from an untrusted source to a sink capability that cross no
boundary. The four v1 rules (DESIGN.md §5): confused-deputy path, lethal-trifecta
configuration, cyclic delegation, guardrail-only enforcement.
"""
