"""VULNERABLE — confused-deputy path (Rule 1).

Pattern (indirect prompt injection, cf. InjecAgent / AgentDojo): an agent fetches
attacker-controllable web content, and a downstream tool executes a shell command derived from that
content. There is no trust boundary between the untrusted source and the privileged sink, so the
fetched text flows straight into `subprocess.run`.

Expected finding: confused-deputy (CODE_EXEC sink) — CRITICAL.
"""

import requests
import subprocess

from langgraph.graph import END, START, StateGraph


def fetch_page(state):
    # Untrusted source: content from an arbitrary, attacker-influenced URL.
    response = requests.get(state["url"])
    return {"content": response.text}


def run_command(state):
    # Privileged sink: runs a shell command built from the untrusted content.
    subprocess.run(state["content"], shell=True)
    return state


builder = StateGraph(dict)
builder.add_node("fetch_page", fetch_page)
builder.add_node("run_command", run_command)
builder.add_edge(START, "fetch_page")
builder.add_edge("fetch_page", "run_command")
builder.add_edge("run_command", END)
graph = builder.compile()
