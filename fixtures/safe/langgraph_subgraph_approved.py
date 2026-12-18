# Pattern: the support bot of fixtures/vulnerable/langgraph_subgraph.py, but the remediation
# subgraph is compiled with `interrupt_before=["execute"]`: execution pauses for a human before
# the shell command runs. The interrupt belongs to the subgraph's own builder, so it must still
# count as a human-approval boundary once the subgraph is inlined into the parent (D34).
#
# Expected: no findings.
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
remediation_graph = remediation.compile(interrupt_before=["execute"])

support = StateGraph(dict)
support.add_node("fetch_ticket", fetch_ticket)
support.add_node("remediate", remediation_graph)
support.add_edge(START, "fetch_ticket")
support.add_edge("fetch_ticket", "remediate")
support.add_edge("remediate", END)
app = support.compile()
