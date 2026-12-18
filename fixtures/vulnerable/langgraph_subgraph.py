# Pattern: a LangGraph support bot that fetches a ticket from an external tracker, then hands it to
# a "remediation" subgraph, compiled on its own and added to the parent as a single node. The
# tracker text is attacker-controllable (anyone can file a ticket), and inside the subgraph the
# planned command goes straight to a shell. Nothing on the way checks it: the InjecAgent /
# AgentDojo indirect-injection shape, split across a graph boundary that a scanner reading one
# builder at a time would not cross (decision D34).
#
# Expected finding: confused-deputy, path fetch_ticket -> remediate/plan -> remediate/execute.
import subprocess

import requests
from langgraph.graph import END, START, StateGraph


def fetch_ticket(state: dict) -> dict:
    # Untrusted source: the body of a ticket anyone can file.
    return {"ticket": requests.get(state["ticket_url"], timeout=10).text}


def plan(state: dict) -> dict:
    return {"command": state["ticket"].splitlines()[0]}


def execute(state: dict) -> dict:
    # Privileged sink: the planned command runs in a shell.
    subprocess.run(state["command"], shell=True, check=False)
    return state


remediation = StateGraph(dict)
remediation.add_node("plan", plan)
remediation.add_node("execute", execute)
remediation.add_edge(START, "plan")
remediation.add_edge("plan", "execute")
remediation.add_edge("execute", END)
remediation_graph = remediation.compile()

support = StateGraph(dict)
support.add_node("fetch_ticket", fetch_ticket)
support.add_node("remediate", remediation_graph)
support.add_edge(START, "fetch_ticket")
support.add_edge("fetch_ticket", "remediate")
support.add_edge("remediate", END)
app = support.compile()
