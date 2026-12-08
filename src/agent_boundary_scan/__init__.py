"""agent-boundary-scan: static analysis for confused-deputy paths in agent/tool graphs.

See DESIGN.md for the architecture, capability taxonomy, trust-boundary definition,
rule set, and severity/confidence model. This package is organized into four stages
that mirror that design:

    extraction/  -> parse MCP manifests and LangGraph source into a normalized IR
    graph/       -> classify node capabilities/sources and build the networkx graph
    rules/       -> find untrusted data that can reach privileged sinks and apply detection rules
    reporting/   -> render findings as console / JSON / SARIF
"""

__version__ = "1.4.0"
