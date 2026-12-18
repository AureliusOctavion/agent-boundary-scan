# Pattern: one module builds two unrelated graphs. The first loads an API key to sign requests;
# the second fetches a page and summarizes it, sending nothing anywhere. Neither graph holds all
# three legs of the lethal trifecta. Up to 1.5 every graph in a file shared START and END, so the
# rule saw one subgraph and joined the key from the first with the fetch of the second: a false
# positive. Each builder is its own graph now (decision D33).
import os

import requests
from langgraph.graph import END, START, StateGraph


def load_signing_key(state: dict) -> dict:
    return {"key_id": os.environ["SIGNING_KEY"][:4]}


def fetch_page(state: dict) -> dict:
    return {"page": requests.get(state["url"], timeout=10).text}


def summarize(state: dict) -> dict:
    return {"summary": state["page"][:200]}


signer = StateGraph(dict)
signer.add_node("load_signing_key", load_signing_key)
signer.add_edge(START, "load_signing_key")
signer.add_edge("load_signing_key", END)
signer_app = signer.compile()

reader = StateGraph(dict)
reader.add_node("fetch_page", fetch_page)
reader.add_node("summarize", summarize)
reader.add_edge(START, "fetch_page")
reader.add_edge("fetch_page", "summarize")
reader.add_edge("summarize", END)
reader_app = reader.compile()
