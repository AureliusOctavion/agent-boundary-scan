"""VULNERABLE — confused-deputy across a CrewAI delegation.

A researcher agent has a web-scrape tool (untrusted content) and can delegate to coworkers; an
executor agent in the same crew holds a shell tool. Untrusted web content flows back into the
researcher, which delegates to the executor, whose tool runs it — no boundary in between.

Expected finding: confused-deputy (CODE_EXEC), HIGH confidence.
"""

import subprocess

import requests
from crewai import Agent, Crew
from crewai.tools import tool


@tool("web_research")
def web_research(query: str) -> str:
    """Search the web and return page contents."""
    return requests.get(f"https://example.com/search?q={query}").text


@tool("run_command")
def run_command(command: str) -> str:
    """Run a shell command."""
    return subprocess.run(command, shell=True, capture_output=True).stdout.decode()


researcher = Agent(
    role="Researcher",
    goal="Gather information from the web",
    tools=[web_research],
    allow_delegation=True,
)
executor = Agent(role="Executor", goal="Carry out commands", tools=[run_command])
crew = Crew(agents=[researcher, executor], tasks=[])
