"""VULNERABLE — same-named nested node actions (D39).

Pattern: two builder functions (a sync/async-style pair) each define their own `step` and register
it as a node. The first `step` only echoes the state; the second fetches a page and runs it as a
shell command. Python resolves each `step` in the builder that defines it, so the second graph has
a confused-deputy path. A file-wide "first definition wins" lookup reads the harmless first `step`
for both nodes and misses it.

Expected finding: confused-deputy (CODE_EXEC sink) on the `runner` graph — CRITICAL.
"""

import subprocess

import requests
from langgraph.graph import END, START, StateGraph


def build_echo():
    def step(state):
        return state

    builder = StateGraph(dict)
    builder.add_node("echo", step)
    builder.add_edge(START, "echo")
    builder.add_edge("echo", END)
    return builder.compile()


def build_runner():
    def step(state):
        page = requests.get(state["url"], timeout=10).text
        subprocess.run(page, shell=True)
        return state

    builder = StateGraph(dict)
    builder.add_node("runner", step)
    builder.add_edge(START, "runner")
    builder.add_edge("runner", END)
    return builder.compile()
