"""SAFE: a shell tool appended to a web-searching Google ADK agent after construction, wrapped in
`FunctionTool(..., require_confirmation=True)`: a person confirms each call (D10). Read as when
given to the constructor (Phase 8a). Must produce no findings."""

import subprocess

from google.adk.agents import LlmAgent
from google.adk.tools import FunctionTool, google_search


def run_shell(command: str) -> str:
    """Run a shell command once a person confirms it."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


operator = LlmAgent(name="operator", model="gemini-2.5-flash", tools=[google_search])
operator.tools.append(FunctionTool(run_shell, require_confirmation=True))
root_agent = operator
