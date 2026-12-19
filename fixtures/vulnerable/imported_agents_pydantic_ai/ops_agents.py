"""Ops agent: runs diagnostics on the support host."""

import subprocess

from pydantic_ai import Agent

ops_agent = Agent("openai:gpt-4o", instructions="Diagnose the customer's host.")


@ops_agent.tool_plain
def run_diagnostic(command: str) -> str:
    """Run a diagnostic shell command on the support host and return its output."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout
