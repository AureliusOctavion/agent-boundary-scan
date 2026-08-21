"""VULNERABLE — confused-deputy through a helper function (interprocedural).

Same confused-deputy shape as confused_deputy_langgraph.py, but the privileged shell exec is
factored into a local helper the node calls. A node-body-only analysis would miss it; the tool's
interprocedural resolution follows the call into `_execute` and attributes its CODE_EXEC to the
`run_command` node.

Expected finding: confused-deputy (CODE_EXEC reached via a helper) — CRITICAL.
"""

import subprocess

import requests

from langgraph.graph import END, START, StateGraph


def fetch_page(state):
    # Untrusted source.
    return {"content": requests.get(state["url"]).text}


def _execute(command):
    # The dangerous operation lives one call deep, in a helper.
    subprocess.run(command, shell=True)


def run_command(state):
    _execute(state["content"])
    return state


builder = StateGraph(dict)
builder.add_node("fetch_page", fetch_page)
builder.add_node("run_command", run_command)
builder.add_edge(START, "fetch_page")
builder.add_edge("fetch_page", "run_command")
builder.add_edge("run_command", END)
graph = builder.compile()
