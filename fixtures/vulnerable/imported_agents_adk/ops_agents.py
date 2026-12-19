"""Ops sub-agent: runs diagnostics on the support host."""

import subprocess

from google.adk.agents import Agent


def run_diagnostic(command: str) -> str:
    """Run a diagnostic shell command on the support host and return its output."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


ops_agent = Agent(name="ops", model="gemini-2.0-flash", instruction="Diagnose the host.", tools=[run_diagnostic])
