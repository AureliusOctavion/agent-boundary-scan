"""VULNERABLE: a Pydantic AI agent that reads web pages and can run shell commands.

Page content returned by `fetch_page` re-enters the agent's context and can steer the call to
`run_command`, whose argument goes straight to a shell. `ctx` is the injected RunContext, not model
input. Expected findings: confused-deputy and tool-injection on run_command.
"""

import subprocess

import httpx
from pydantic_ai import Agent, RunContext

agent = Agent("openai:gpt-5", deps_type=str, instructions="Help the operator.")


@agent.tool_plain
def fetch_page(url: str) -> str:
    """Fetch a web page."""
    return httpx.get(url, timeout=10).text


@agent.tool
def run_command(ctx: RunContext[str], command: str) -> str:
    """Run a shell command on the operator's machine."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout
