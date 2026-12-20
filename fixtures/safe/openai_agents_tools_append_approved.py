"""SAFE: a shell tool added to a web-search OpenAI Agents agent after construction, declared
`@function_tool(needs_approval=True)`: a person approves each call (D22). Read as when given to
the constructor (Phase 8a). Must produce no findings."""

import subprocess

from agents import Agent, WebSearchTool, function_tool


@function_tool(needs_approval=True)
def run_shell(command: str) -> str:
    """Run a shell command once a person approves it."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


researcher = Agent(name="researcher", instructions="Research.", tools=[WebSearchTool()])
researcher.tools.extend([run_shell])
