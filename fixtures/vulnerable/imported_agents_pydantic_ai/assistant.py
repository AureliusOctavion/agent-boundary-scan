"""Support assistant (Pydantic AI, D35).

The support agent fetches a ticket from the web; its escalation tool runs the ops agent from
ops_agents.py (agent delegation), whose tool runs shell commands.
"""

import requests
from pydantic_ai import Agent

from ops_agents import ops_agent

support = Agent("openai:gpt-4o", instructions="Resolve the customer's ticket.")


@support.tool_plain
def fetch_ticket(url: str) -> str:
    """Fetch a customer ticket page."""
    return requests.get(url, timeout=10).text


@support.tool_plain
def escalate_to_ops(task: str) -> str:
    """Hand a diagnosis task to the ops agent."""
    return ops_agent.run_sync(task).output


if __name__ == "__main__":
    print(support.run_sync("Resolve https://tickets.example.com/4711").output)
