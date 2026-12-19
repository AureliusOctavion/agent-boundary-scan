"""VULNERABLE — a handoff loop between agents that each have tools (OpenAI Agents SDK, D38).

Triage hands off to the booking agent, which hands back to triage: the customer-service shape.
Both agents have their own tools, and the booking agent's tool runs a shell command. Up to 1.6.0
the rule left out every agent with tools, so this loop was never reported. The loop lets a
conversation re-enter the booking agent's privileged tool any number of times, around whatever
per-handoff limits each agent applies.
"""

import subprocess

from agents import Agent, Runner, function_tool


@function_tool
def lookup_booking(reference: str) -> str:
    """Look up a booking by its reference."""
    return BOOKINGS.get(reference, "not found")


@function_tool
def rebook(command: str) -> str:
    """Run the rebooking script on the reservations host."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


booking_agent = Agent(name="Booking", instructions="Change the booking.", tools=[rebook])
triage_agent = Agent(
    name="Triage",
    instructions="Route the customer.",
    tools=[lookup_booking],
    handoffs=[booking_agent],
)
booking_agent.handoffs.append(triage_agent)

BOOKINGS: dict[str, str] = {}

if __name__ == "__main__":
    print(Runner.run_sync(triage_agent, "Move my flight").final_output)
