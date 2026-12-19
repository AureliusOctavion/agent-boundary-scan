"""Support crew (CrewAI, D35).

The support lead reads a ticket from the web and may delegate to its coworker, the ops engineer
from ops_agents.py, whose tool runs shell commands: a cross-file confused-deputy path through
CrewAI's delegate-to-coworker.
"""

import requests
from crewai import Agent, Crew, Task
from crewai.tools import tool

from ops_agents import ops_engineer


@tool("fetch_ticket")
def fetch_ticket(url: str) -> str:
    """Fetch a customer ticket page."""
    return requests.get(url, timeout=10).text


lead = Agent(
    role="Support lead",
    goal="Resolve the customer's ticket",
    backstory="Triages incoming tickets.",
    tools=[fetch_ticket],
    allow_delegation=True,
)

resolve = Task(description="Resolve ticket {url}", expected_output="A fix", agent=lead)

crew = Crew(agents=[lead, ops_engineer], tasks=[resolve])
