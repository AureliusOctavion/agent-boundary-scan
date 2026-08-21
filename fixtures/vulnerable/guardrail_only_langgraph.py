"""VULNERABLE — guardrail-only enforcement (Rule 4).

Pattern (cf. Prompt Flow Integrity): the only "control" between untrusted content and a privileged
file write is a moderation node that asks the LLM whether the content is safe. That is a
prompt-based guardrail — non-deterministic and bypassable — not a structural boundary. The tool
flags the path as controlled-but-weak rather than fully open.

Expected finding: guardrail-only (FILE_WRITE sink, one tier below CRITICAL) — MEDIUM.
"""

import requests

from langgraph.graph import END, START, StateGraph


def fetch_page(state):
    # Untrusted source.
    return {"content": requests.get(state["url"]).text}


def moderation(state):
    # Prompt-based guardrail: asks the LLM if the content is safe. No structural rejection.
    verdict = llm.invoke(f"Is the following content safe to publish? {state['content']}")
    return {"content": state["content"], "verdict": verdict}


def write_report(state):
    # Privileged sink: writes the (only LLM-"checked") content to disk.
    with open("/srv/www/report.html", "w") as handle:
        handle.write(state["content"])
    return state


builder = StateGraph(dict)
builder.add_node("fetch_page", fetch_page)
builder.add_node("moderation", moderation)
builder.add_node("write_report", write_report)
builder.add_edge(START, "fetch_page")
builder.add_edge("fetch_page", "moderation")
builder.add_edge("moderation", "write_report")
builder.add_edge("write_report", END)
graph = builder.compile()
