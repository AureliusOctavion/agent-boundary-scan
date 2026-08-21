"""SAFE — compile(interrupt_before=[...]) gates the privileged action with a human pause.

Same untrusted->exec shape, but the graph is compiled with `interrupt_before=["run_command"]`, so
execution pauses for human review before the shell command runs. That is a human-in-the-loop trust
boundary at the sink, so the path must NOT be flagged.
"""

import subprocess

from langgraph.graph import END, START, StateGraph


def retrieve_docs(state):
    return {"content": vectorstore.similarity_search(state["query"])}


def run_command(state):
    subprocess.run(state["content"], shell=True)
    return state


builder = StateGraph(dict)
builder.add_node("retrieve_docs", retrieve_docs)
builder.add_node("run_command", run_command)
builder.add_edge(START, "retrieve_docs")
builder.add_edge("retrieve_docs", "run_command")
builder.add_edge("run_command", END)
graph = builder.compile(interrupt_before=["run_command"])
