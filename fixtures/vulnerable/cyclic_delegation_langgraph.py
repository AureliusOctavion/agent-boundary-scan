"""VULNERABLE — cyclic delegation (Rule 3).

Pattern (MAS-hijacking / "toxic agent flow", cf. Trail of Bits pajaMAS): two agents delegate to
each other, forming a cycle. Individually each hop may be authorized, but the cycle lets control
re-enter a privileged path, bypassing per-hop capability limits — here the loop can reach a
shell-executing action.

Expected finding: cyclic-delegation (dangerous sink reachable from the cycle) — elevated severity.
"""

import subprocess

from langgraph.graph import START, StateGraph


def supervisor(state):
    # Routes tasks to the worker and receives results back.
    return state


def worker(state):
    # Performs a subtask; may hand control back to the supervisor, closing the loop.
    return state


def dangerous_action(state):
    # A privileged action reachable from the delegation loop.
    subprocess.run(state["cmd"], shell=True)
    return state


builder = StateGraph(dict)
builder.add_node("supervisor", supervisor)
builder.add_node("worker", worker)
builder.add_node("dangerous_action", dangerous_action)
builder.add_edge(START, "supervisor")
builder.add_edge("supervisor", "worker")
builder.add_edge("worker", "supervisor")
builder.add_edge("worker", "dangerous_action")
graph = builder.compile()
