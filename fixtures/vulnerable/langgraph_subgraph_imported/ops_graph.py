# The operations subgraph: it plans a command from the incoming text and runs it in a shell. On its
# own it has no untrusted input; the danger comes from where it is used (support.py).
import subprocess

from langgraph.graph import END, START, StateGraph


def plan(state: dict) -> dict:
    return {"command": state["ticket"].splitlines()[0]}


def execute(state: dict) -> dict:
    subprocess.run(state["command"], shell=True, check=False)
    return state


ops = StateGraph(dict)
ops.add_node("plan", plan)
ops.add_node("execute", execute)
ops.add_edge(START, "plan")
ops.add_edge("plan", "execute")
ops.add_edge("execute", END)
ops_graph = ops.compile()
