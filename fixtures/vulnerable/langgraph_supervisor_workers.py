"""VULNERABLE — a LangGraph supervisor routing to two tool-using workers (D38).

The supervisor sends work to a researcher and a coder, both `create_react_agent` workers with their
own tools, and each worker returns to the supervisor. The coder's tool runs shell commands. Up to
1.6.0 both workers were left out of cycle detection for having tools, so the loop was never
reported. The ReAct loop inside each worker is not a separate graph node and is not what is
flagged.
"""

import subprocess

import requests
from langchain_core.tools import tool
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import create_react_agent


@tool
def web_search(url: str) -> str:
    """Fetch a web page."""
    return requests.get(url, timeout=10).text


@tool
def run_shell(cmd: str) -> str:
    """Run a shell command."""
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


researcher = create_react_agent("openai:gpt-4o", [web_search])
coder = create_react_agent("openai:gpt-4o", [run_shell])


def supervisor(state):
    return {"next": state["next"]}


builder = StateGraph(dict)
builder.add_node("supervisor", supervisor)
builder.add_node("researcher", researcher)
builder.add_node("coder", coder)
builder.add_edge(START, "supervisor")
builder.add_conditional_edges(
    "supervisor", lambda s: s["next"], {"researcher": "researcher", "coder": "coder"}
)
builder.add_edge("researcher", "supervisor")
builder.add_edge("coder", "supervisor")
graph = builder.compile()
