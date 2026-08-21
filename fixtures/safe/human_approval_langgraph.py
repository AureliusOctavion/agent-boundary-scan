"""SAFE — a human-in-the-loop approval gates the privileged action.

Same shape as the confused-deputy fixture, but a LangGraph `interrupt()` node pauses for explicit
human review before the shell command runs. The untrusted->privileged path crosses a real trust
boundary, so it must NOT be flagged.
"""

import subprocess

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt


def retrieve_docs(state):
    # Untrusted source (RAG retrieval), but not itself a privileged sink.
    docs = vectorstore.similarity_search(state["query"])
    return {"content": docs}


def human_approval(state):
    # Human-in-the-loop: execution pauses here for explicit review/approval.
    decision = interrupt({"content": state["content"]})
    return {"content": state["content"], "approved": decision}


def run_command(state):
    subprocess.run(state["content"], shell=True)
    return state


builder = StateGraph(dict)
builder.add_node("retrieve_docs", retrieve_docs)
builder.add_node("human_approval", human_approval)
builder.add_node("run_command", run_command)
builder.add_edge(START, "retrieve_docs")
builder.add_edge("retrieve_docs", "human_approval")
builder.add_edge("human_approval", "run_command")
builder.add_edge("run_command", END)
graph = builder.compile()
