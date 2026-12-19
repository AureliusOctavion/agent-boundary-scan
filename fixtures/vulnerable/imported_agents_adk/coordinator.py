"""Support coordinator (Google ADK, D35).

The coordinator fetches a customer ticket from the web and transfers to the ops sub-agent defined
in ops_agents.py, which runs shell commands: untrusted ticket text reaches a shell across files.
"""

import requests
from google.adk.agents import Agent

from ops_agents import ops_agent


def fetch_ticket(url: str) -> str:
    """Fetch a customer ticket page."""
    return requests.get(url, timeout=10).text


root_agent = Agent(name="coordinator", model="gemini-2.0-flash", tools=[fetch_ticket], sub_agents=[ops_agent])
