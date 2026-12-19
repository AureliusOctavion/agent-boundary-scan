"""Support desk entry point (OpenAI Agents SDK, D35).

The triage agent reads a customer ticket from the web, then hands off to the ops agent defined in
ops_agents.py, whose tool runs a shell command. The ticket text is attacker-controlled, so it can
steer the ops agent's command: a confused-deputy path that crosses files.
"""

import requests
from agents import Agent, Runner, function_tool

from ops_agents import ops_agent


@function_tool
def fetch_ticket(url: str) -> str:
    """Fetch a customer ticket page."""
    return requests.get(url, timeout=10).text


triage = Agent(name="Triage", instructions="Read the ticket and route it.", tools=[fetch_ticket], handoffs=[ops_agent])


if __name__ == "__main__":
    print(Runner.run_sync(triage, "https://tickets.example.com/4711").final_output)
