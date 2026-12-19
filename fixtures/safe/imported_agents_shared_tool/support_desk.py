"""Support desk (OpenAI Agents SDK, D35, D19).

The triage agent searches the web (untrusted content) and hands off to the ops agent from
ops_agents.py. Both agents use the same shared tool from tools.py, and that tool needs human
approval on every call, so web content reaches the shell only through an approval: no finding.
Both files resolve the tool to one definition, so it is one node, approved from both sides.
"""

from agents import Agent, WebSearchTool

from ops_agents import ops_agent
from tools import run_diagnostic

triage = Agent(name="Triage", instructions="Route the ticket.", tools=[WebSearchTool(), run_diagnostic], handoffs=[ops_agent])
