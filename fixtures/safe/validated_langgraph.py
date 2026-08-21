"""SAFE — a deterministic validator with a rejection path gates the privileged action.

The target derived from untrusted retrieval must pass a regex allowlist check that raises on
mismatch before the egress call runs. That is a structural boundary (check + rejection), so the
path must NOT be flagged.
"""

import re

import requests

from langgraph.graph import END, START, StateGraph


def retrieve_docs(state):
    # Untrusted source (RAG retrieval).
    docs = vectorstore.similarity_search(state["query"])
    return {"target": docs}


def check_allowlist(state):
    # Deterministic boundary: allowlist check with a rejection path.
    if not re.fullmatch(r"https://trusted\.example\.com/[a-z0-9/]+", state["target"]):
        raise ValueError("target is not in the allowlist")
    return state


def send_result(state):
    # Privileged egress sink, reached only after validation.
    return {"status": requests.post(state["target"], json={"ok": True})}


builder = StateGraph(dict)
builder.add_node("retrieve_docs", retrieve_docs)
builder.add_node("check_allowlist", check_allowlist)
builder.add_node("send_result", send_result)
builder.add_edge(START, "retrieve_docs")
builder.add_edge("retrieve_docs", "check_allowlist")
builder.add_edge("check_allowlist", "send_result")
builder.add_edge("send_result", END)
graph = builder.compile()
