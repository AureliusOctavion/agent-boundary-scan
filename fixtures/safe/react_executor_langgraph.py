"""SAFE — ReAct loops reaching a privileged tool, with a ToolNode and with a hand-written executor.

`assistant <-> tools` and `planner <-> run_tools` are each the normal ReAct shape: a model node and
the node that runs its tool calls. Neither is agent-to-agent delegation (D38), even though the tool
they reach runs a command. The command is fixed (the tool's input never reaches it) and nothing
untrusted enters the graph, so there is no finding of any kind.
"""

import subprocess

from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode


@tool
def repo_status(note: str) -> str:
    """Report the working tree status of the deployment repository."""
    return subprocess.run(["git", "status", "--short"], capture_output=True, text=True).stdout


TOOLS = {"repo_status": repo_status}


def assistant(state):
    return {"messages": [model.bind_tools([repo_status]).invoke(state["messages"])]}


builder = StateGraph(dict)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode([repo_status]))
builder.add_edge(START, "assistant")
builder.add_edge("assistant", "tools")
builder.add_edge("tools", "assistant")
builder.add_edge("assistant", END)
graph = builder.compile()


def planner(state):
    return {"messages": [model.bind_tools([repo_status]).invoke(state["messages"])]}


def run_tools(state):
    # Hand-written executor: runs each tool call the model made.
    calls = state["messages"][-1].tool_calls
    return {"messages": [TOOLS[c["name"]].invoke(c["args"]) for c in calls]}


manual = StateGraph(dict)
manual.add_node("planner", planner)
manual.add_node("run_tools", run_tools)
manual.add_edge(START, "planner")
manual.add_edge("planner", "run_tools")
manual.add_edge("run_tools", "planner")
manual.add_edge("planner", END)
manual_graph = manual.compile()
