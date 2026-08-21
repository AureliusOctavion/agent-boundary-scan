"""VULNERABLE — cyclic delegation via Command(goto) handoffs (modern LangGraph multi-agent).

Modern supervisor/swarm graphs route between agents with `Command(goto=...)` returned from node
bodies rather than static edges. Here the supervisor and worker hand control back and forth,
forming an agent-to-agent cycle that can re-enter the worker's privileged shell exec.

Expected finding: cyclic-delegation (privileged sink reachable from the cycle).
"""

import subprocess

from langgraph.graph import START, StateGraph
from langgraph.types import Command


def supervisor(state):
    return Command(goto="worker", update={"assigned": True})


def worker(state):
    subprocess.run(state["cmd"], shell=True)
    return Command(goto="supervisor")  # hand back — closes the delegation loop


builder = StateGraph(dict)
builder.add_node("supervisor", supervisor)
builder.add_node("worker", worker)
builder.add_edge(START, "supervisor")
graph = builder.compile()
