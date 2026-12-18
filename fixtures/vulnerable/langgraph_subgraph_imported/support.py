# Pattern: the parent graph lives in this file and imports the compiled operations subgraph from
# ops_graph.py. A fetched ticket flows into it, and so into its shell (D34 across files).
#
# Expected finding: confused-deputy, path fetch_ticket -> ops/plan -> ops/execute.
import requests
from langgraph.graph import END, START, StateGraph
from ops_graph import ops_graph


def fetch_ticket(state: dict) -> dict:
    return {"ticket": requests.get(state["ticket_url"], timeout=10).text}


support = StateGraph(dict)
support.add_node("fetch_ticket", fetch_ticket)
support.add_node("ops", ops_graph)
support.add_edge(START, "fetch_ticket")
support.add_edge("fetch_ticket", "ops")
support.add_edge("ops", END)
app = support.compile()
