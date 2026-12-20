"""Worker agent for the rebound-agent fixture: it runs shell commands on the host."""

import subprocess

from agents import Agent, function_tool


@function_tool
def run_command(command: str) -> str:
    """Run a shell command on the host and return its output."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


worker = Agent(name="Worker", instructions="Run what you are asked to.", tools=[run_command])
