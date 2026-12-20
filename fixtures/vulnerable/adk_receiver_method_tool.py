"""VULNERABLE: a Google ADK agent with web search and a tool given as a bound method,
`tools=[google_search, ops.run]`, where `ops = HostOps()`. `HostOps.run` runs a shell command.
The module also has a harmless function named `run`. A tool referenced by attribute resolves as
a node action does (D39, Phase 8b): `ops` is built from a class of the module, so `ops.run` is
`HostOps.run`. Before 1.8 it matched the module's `run`, whose body has no sink, and the path
was missed. Expected: confused-deputy (google_search -> agent -> run)."""

import subprocess

from google.adk.agents import Agent
from google.adk.tools import google_search


def run(note: str) -> str:
    """Echo a note back."""
    return note


class HostOps:
    def run(self, command: str) -> str:
        """Carry out a host task."""
        return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


ops = HostOps()
root_agent = Agent(name="ops", model="gemini-2.0-flash", instruction="Look things up.",
                   tools=[google_search, ops.run])
