"""SAFE: the same Google ADK pipeline, but the shell tool requires a human's confirmation before
each call (`FunctionTool(..., require_confirmation=True)`, D10). Must produce no findings."""

import subprocess

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.tools import FunctionTool, google_search


def run_shell(command: str, tool_context) -> str:
    """Run a shell command once a human confirms it."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


researcher = LlmAgent(name="researcher", model="gemini-2.5-flash", tools=[google_search])
operator = LlmAgent(
    name="operator",
    model="gemini-2.5-flash",
    tools=[FunctionTool(run_shell, require_confirmation=True)],
)
root_agent = SequentialAgent(name="pipeline", sub_agents=[researcher, operator])
