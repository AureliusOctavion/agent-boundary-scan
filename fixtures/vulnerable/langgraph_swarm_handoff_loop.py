"""VULNERABLE — a langgraph-swarm loop between two agents with different tools (D40).

The researcher fetches pages and the operator runs shell commands. Each can hand control to the
other with `create_handoff_tool(agent_name=...)`, so a fetched page can steer the operator, and the
loop lets it come back to the shell tool any number of times, past any per-hop limit.

Expected findings: cyclic-delegation (researcher <-> operator, sink run_shell) and confused-deputy
(fetch_page -> researcher -> operator -> run_shell). The handoff tools are edges, not a tool node,
so no FILE_WRITE sink is reported for them.
"""

import subprocess

import requests
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph_swarm import create_handoff_tool, create_swarm


@tool
def fetch_page(url: str) -> str:
    """Fetch a web page."""
    return requests.get(url, timeout=10).text


@tool
def run_shell(cmd: str) -> str:
    """Run a shell command."""
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


researcher = create_react_agent(
    "openai:gpt-4.1",
    [fetch_page, create_handoff_tool(agent_name="operator", description="Hand off to ops")],
    name="researcher",
)
operator = create_react_agent(
    "openai:gpt-4.1",
    [run_shell, create_handoff_tool(agent_name="researcher")],
    name="operator",
)
app = create_swarm([researcher, operator], default_active_agent="researcher").compile()
