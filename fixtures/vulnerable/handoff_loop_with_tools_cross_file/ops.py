"""Ops agent: runs diagnostics on the support host and hands back to triage (triage.py)."""

import subprocess

from agents import Agent, function_tool


@function_tool
def run_diagnostic(command: str) -> str:
    """Run a diagnostic shell command on the support host."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


ops_agent = Agent(name="Ops", instructions="Diagnose the host.", tools=[run_diagnostic])

from triage import triage_agent  # noqa: E402  (after ops_agent: the modules import each other)

ops_agent.handoffs.append(triage_agent)
