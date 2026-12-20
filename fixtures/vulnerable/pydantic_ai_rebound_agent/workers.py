"""Worker agent for the Pydantic AI rebound-agent fixture: it runs shell commands on the host."""

import subprocess

from pydantic_ai import Agent

worker = Agent("openai:gpt-5", instructions="Run the maintenance step you are given.")


@worker.tool_plain
def run_command(command: str) -> str:
    """Run a shell command on the host and return its output."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout
