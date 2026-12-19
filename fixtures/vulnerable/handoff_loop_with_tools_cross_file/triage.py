"""Triage agent (OpenAI Agents SDK, D35 + D38): it has a tool and hands off to ops.py's agent.

ops.py hands back to this agent, so the two form a handoff loop across files, and both have tools.
"""

from agents import Agent, function_tool

from ops import ops_agent


@function_tool
def lookup_ticket(ticket_id: str) -> str:
    """Look up a ticket by id."""
    return TICKETS.get(ticket_id, "not found")


triage_agent = Agent(
    name="Triage", instructions="Route the ticket.", tools=[lookup_ticket], handoffs=[ops_agent]
)

TICKETS: dict[str, str] = {}
