"""Support team (AutoGen AgentChat, D35).

A round-robin team: the triage agent fetches a ticket from the web into the shared conversation,
and the ops participant from ops_agents.py, which runs shell commands, reads that conversation.
"""

import asyncio

import requests
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient

from ops_agents import ops_agent


def fetch_ticket(url: str) -> str:
    """Fetch a customer ticket page."""
    return requests.get(url, timeout=10).text


client = OpenAIChatCompletionClient(model="gpt-4o")
triage = AssistantAgent("triage", model_client=client, tools=[fetch_ticket])
team = RoundRobinGroupChat([triage, ops_agent], termination_condition=MaxMessageTermination(6))


if __name__ == "__main__":
    asyncio.run(team.run(task="Resolve https://tickets.example.com/4711"))
