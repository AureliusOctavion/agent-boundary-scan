"""VULNERABLE: a Google ADK pipeline where a search sub-agent feeds an operator sub-agent that can
run shell commands. Search results are attacker-influenceable web content.

Expected findings: confused-deputy and tool-injection on run_shell.
"""

import subprocess

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.tools import google_search


def run_shell(command: str, tool_context) -> str:
    """Run a shell command."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


researcher = LlmAgent(name="researcher", model="gemini-2.5-flash", tools=[google_search])
operator = LlmAgent(name="operator", model="gemini-2.5-flash", tools=[run_shell])
root_agent = SequentialAgent(name="pipeline", sub_agents=[researcher, operator])
