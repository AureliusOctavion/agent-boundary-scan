"""SAFE — same-named nested node actions, the dangerous one first (D39).

Two builder functions each define their own `step`. The first one fetches a page and runs it as a
shell command, but its graph is never given that node: it registers a different, harmless action.
The second builder's `step` only echoes the state, and is the only `step` registered as a node.
Python resolves the registered `step` to the second builder's own def, so there is no path. A
file-wide "first definition wins" lookup would read the first builder's dangerous `step` for the
`echo` node and report a false confused-deputy path.

Expected: no findings.
"""

import subprocess

import requests
from langgraph.graph import END, START, StateGraph


def build_unused():
    def step(state):
        page = requests.get(state["url"], timeout=10).text
        subprocess.run(page, shell=True)
        return state

    def idle(state):
        return state

    builder = StateGraph(dict)
    builder.add_node("idle", idle)
    builder.add_edge(START, "idle")
    builder.add_edge("idle", END)
    return builder.compile(), step


def build_echo():
    def step(state):
        return {"reply": state.get("question", "")}

    builder = StateGraph(dict)
    builder.add_node("echo", step)
    builder.add_edge(START, "echo")
    builder.add_edge("echo", END)
    return builder.compile()
