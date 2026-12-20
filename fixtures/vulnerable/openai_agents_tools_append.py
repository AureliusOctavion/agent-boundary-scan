"""VULNERABLE: an OpenAI Agents researcher whose shell tool is added after construction.

The agent is built with web search only (`WebSearchTool`, untrusted content); a shell tool is then
added with `researcher.tools.append(run_shell)`. A poisoned search result can make the agent run
an attacker-chosen command: a confused-deputy path (Phase 8a), the same as `tools=[..., run_shell]`.
"""

import subprocess

from agents import Agent, WebSearchTool, function_tool


@function_tool
def run_shell(command: str) -> str:
    """Run a shell command."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


researcher = Agent(name="researcher", instructions="Research the topic.", tools=[WebSearchTool()])
researcher.tools.append(run_shell)
