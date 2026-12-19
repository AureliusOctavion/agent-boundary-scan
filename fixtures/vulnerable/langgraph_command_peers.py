"""VULNERABLE — two LangGraph agents with different tools handing off to each other (D38).

The researcher (which fetches pages) and the coder (which runs shell commands) pass control back
and forth with `Command(goto=...)`. Each has its own tools, and neither runs the other's, so this
is a loop between two agents rather than a model node and its tool executor. A fetched page can
steer the coder, and the loop lets it re-enter the shell tool any number of times.
"""

import subprocess
from typing import Literal

import requests
from langchain_core.tools import tool
from langgraph.graph import START, StateGraph
from langgraph.types import Command


@tool
def fetch_page(url: str) -> str:
    """Fetch a web page."""
    return requests.get(url, timeout=10).text


@tool
def run_shell(cmd: str) -> str:
    """Run a shell command."""
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


def researcher(state) -> Command[Literal["coder"]]:
    reply = model.bind_tools([fetch_page]).invoke(state["messages"])
    return Command(goto="coder", update={"messages": [reply]})


def coder(state) -> Command[Literal["researcher"]]:
    reply = model.bind_tools([run_shell]).invoke(state["messages"])
    return Command(goto="researcher", update={"messages": [reply]})


builder = StateGraph(dict)
builder.add_node("researcher", researcher)
builder.add_node("coder", coder)
builder.add_edge(START, "researcher")
graph = builder.compile()
