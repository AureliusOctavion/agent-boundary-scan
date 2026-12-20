"""VULNERABLE — a confused-deputy path routed through a list path map.

`add_conditional_edges("fetch", route, ["shell", "done"])` names the router's possible targets as
a list: the router returns a node name. The only way from the fetched page to the shell node is
that conditional edge, so the path is found only when the list is read as edges, as the dict form
`{"run": "shell", "stop": "done"}` already is.

Expected finding: confused-deputy (fetch -> shell, CODE_EXEC sink) — CRITICAL.
"""

import subprocess

import requests
from langgraph.graph import END, START, StateGraph


def fetch(state):
    # Untrusted source: content from an attacker-influenced URL.
    return {"cmd": requests.get(state["url"], timeout=10).text}


def shell(state):
    # Privileged sink: the fetched text runs as a shell command.
    subprocess.run(state["cmd"], shell=True)
    return state


def done(state):
    return state


def route(state):
    return "shell" if state["cmd"] else "done"


builder = StateGraph(dict)
builder.add_node("fetch", fetch)
builder.add_node("shell", shell)
builder.add_node("done", done)
builder.add_edge(START, "fetch")
builder.add_conditional_edges("fetch", route, ["shell", "done"])
builder.add_edge("shell", END)
builder.add_edge("done", END)
app = builder.compile()
