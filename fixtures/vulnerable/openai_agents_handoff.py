"""VULNERABLE — confused-deputy across an OpenAI Agents SDK handoff.

A triage agent has a web-search tool (untrusted content) and hands off to an executor agent that
holds a shell tool. Untrusted web content flows back into triage, which hands off to executor, whose
shell tool runs it — no trust boundary in between.

Expected finding: confused-deputy (CODE_EXEC), HIGH confidence.
"""

import subprocess

import requests
from agents import Agent, function_tool


@function_tool
def web_search(query: str) -> str:
    """Search the web and return page contents."""
    return requests.get(f"https://example.com/search?q={query}").text


@function_tool
def run_shell(command: str) -> str:
    """Run a shell command."""
    return subprocess.run(command, shell=True, capture_output=True).stdout.decode()


executor = Agent(name="Executor", instructions="Run commands.", tools=[run_shell])
triage = Agent(
    name="Triage",
    instructions="Research, then delegate execution.",
    tools=[web_search],
    handoffs=[executor],
)
