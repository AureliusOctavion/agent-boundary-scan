"""VULNERABLE — a langgraph-swarm loop between two agents that share a tool (D41).

The triager and the fixer both hold `run_shell`, and each can hand control to the other with
`create_handoff_tool(agent_name=...)`. A fetched page read by the triager can steer the fixer, and
the loop lets it return to the shell tool any number of times, past any per-hop limit.

Two LangGraph nodes sharing a tool is the shape D38 drops as an `agent <-> executor` ReAct loop.
The handoff edges mark this pair as agents handing off (D41), so the loop is reported.

Expected finding: cyclic-delegation (triager <-> fixer, sink run_shell).
"""

import subprocess

import requests
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph_swarm import create_handoff_tool, create_swarm


@tool
def fetch_issue(url: str) -> str:
    """Fetch an issue page."""
    return requests.get(url, timeout=10).text


@tool
def run_shell(cmd: str) -> str:
    """Run a shell command."""
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


triager = create_react_agent(
    "openai:gpt-4.1",
    [fetch_issue, run_shell, create_handoff_tool(agent_name="fixer")],
    name="triager",
)
fixer = create_react_agent(
    "openai:gpt-4.1",
    [run_shell, create_handoff_tool(agent_name="triager")],
    name="fixer",
)
app = create_swarm([triager, fixer], default_active_agent="triager").compile()
