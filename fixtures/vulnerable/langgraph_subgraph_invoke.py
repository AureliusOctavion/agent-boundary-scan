# Pattern: the remediation subgraph is not added as a node; a parent node's body runs it with
# `remediation_graph.invoke(...)`, passing along the fetched ticket. That is a delegation to the
# subgraph (D34), so the ticket that reaches `delegate` also reaches the shell inside it.
#
# Expected finding: confused-deputy, path fetch_ticket -> delegate -> ... -> delegate/execute.
import subprocess

import requests
from langgraph.graph import END, START, StateGraph


def fetch_ticket(state: dict) -> dict:
    return {"ticket": requests.get(state["ticket_url"], timeout=10).text}


def plan(state: dict) -> dict:
    return {"command": state["ticket"].splitlines()[0]}


def execute(state: dict) -> dict:
    subprocess.run(state["command"], shell=True, check=False)
    return state


remediation = StateGraph(dict)
remediation.add_node("plan", plan)
remediation.add_node("execute", execute)
remediation.add_edge(START, "plan")
remediation.add_edge("plan", "execute")
remediation.add_edge("execute", END)
remediation_graph = remediation.compile()


def delegate(state: dict) -> dict:
    result = remediation_graph.invoke({"ticket": state["ticket"]})
    return {"resolution": result.get("command", "")}


support = StateGraph(dict)
support.add_node("fetch_ticket", fetch_ticket)
support.add_node("delegate", delegate)
support.add_edge(START, "fetch_ticket")
support.add_edge("fetch_ticket", "delegate")
support.add_edge("delegate", END)
app = support.compile()
