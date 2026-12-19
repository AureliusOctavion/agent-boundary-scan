"""Ops agents for the support desk: they run diagnostics on the support host."""

import subprocess

from agents import Agent, function_tool


@function_tool
def run_diagnostic(command: str) -> str:
    """Run a diagnostic shell command on the support host and return its output."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


ops_agent = Agent(name="Ops", instructions="Diagnose the issue on the host.", tools=[run_diagnostic])
