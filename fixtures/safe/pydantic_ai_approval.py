"""SAFE: the same Pydantic AI agent, but the command tool requires human approval before it runs
(`requires_approval=True`, a human-in-the-loop boundary, D10) and the feed tool reads one fixed URL.
Must produce no findings."""

import subprocess

import httpx
from pydantic_ai import Agent, RunContext

agent = Agent("openai:gpt-5", deps_type=str)


@agent.tool_plain
def status_feed() -> str:
    """Read the fixed status feed."""
    return httpx.get("https://status.example.com/feed", timeout=10).text


@agent.tool(requires_approval=True)
def run_command(ctx: RunContext[str], command: str) -> str:
    """Run a shell command after a human approves it."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout
