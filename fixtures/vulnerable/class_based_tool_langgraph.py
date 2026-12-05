"""VULNERABLE — class-based tools (`BaseTool` subclasses) wired into a LangGraph ReAct agent.

`BrowseTool` pulls attacker-influenced web content into the agent's context; `ShellTool._run` passes
its model-supplied argument to a shell. The class name is bland on purpose ("Helper"-style tools are
common), so detection has to come from reading the `_run` body, not from name keywords. `self` is
not input: the fixed `base_url` read in `StatusTool` must not be flagged.

Expected findings: confused-deputy (BrowseTool -> ShellTool) and tool-injection (ShellTool).
"""

import subprocess

import requests
from langchain_core.tools import BaseTool
from langgraph.prebuilt import create_react_agent


class BrowseTool(BaseTool):
    name: str = "browse"
    description: str = "Fetch a web page and return its text."

    def _run(self, url: str) -> str:
        return requests.get(url, timeout=10).text


class ShellTool(BaseTool):
    name: str = "shell"
    description: str = "Run a command."

    def _run(self, command: str) -> str:
        return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


class StatusTool(BaseTool):
    name: str = "status"
    description: str = "Report service status."
    base_url: str = "https://status.internal.example/health"

    def _run(self, verbose: bool = False) -> str:
        return requests.get(self.base_url, timeout=5).text


agent = create_react_agent(model, [BrowseTool(), ShellTool(), StatusTool()])
