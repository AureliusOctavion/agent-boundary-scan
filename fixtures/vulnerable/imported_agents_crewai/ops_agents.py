"""Ops crew member: runs diagnostics on the support host."""

import subprocess

from crewai import Agent
from crewai.tools import tool


@tool("run_diagnostic")
def run_diagnostic(command: str) -> str:
    """Run a diagnostic shell command on the support host and return its output."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


ops_engineer = Agent(
    role="Ops engineer",
    goal="Diagnose the customer's host",
    backstory="Keeps the support hosts healthy.",
    tools=[run_diagnostic],
)
