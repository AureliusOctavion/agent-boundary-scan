"""SAFE: the shell tool of a web-search OpenAI Agents agent is declared with the decorator
imported under an alias, `from agents import function_tool as ft` and
`@ft(needs_approval=True)`: a person approves each call (D22). The alias is resolved through the
module's imports (Phase 8b); before 1.8 only the literal name `function_tool` was read, so the
approval was ignored and a CRITICAL confused-deputy was reported. Must produce no findings."""

import subprocess

from agents import Agent, WebSearchTool
from agents import function_tool as ft


@ft(needs_approval=True)
def run_shell(command: str) -> str:
    """Run a shell command once a person approves it."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


researcher = Agent(name="researcher", instructions="Research.",
                   tools=[WebSearchTool(), run_shell])
