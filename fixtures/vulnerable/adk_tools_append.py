"""VULNERABLE: a Google ADK coordinator whose delegates are attached after construction.

The coordinator searches the web (`google_search`, untrusted content). Its worker, which can run
shell commands, is attached later with `boss.tools.append(AgentTool(agent=worker))`, and an
archivist that writes files with `boss.sub_agents.append(archivist)`. A poisoned search result
can make the coordinator call the worker or transfer to the archivist with attacker-chosen input:
two confused-deputy paths (Phase 8a), the same paths as when both are passed to the constructor.
"""

import subprocess

from google.adk.agents import Agent
from google.adk.tools import google_search
from google.adk.tools.agent_tool import AgentTool


def run_shell(command: str) -> str:
    """Run a shell command."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


def save_report(path: str, text: str) -> str:
    """Write a report to disk."""
    with open(path, "w") as fh:
        fh.write(text)
    return path


worker = Agent(name="worker", model="gemini-2.5-flash", tools=[run_shell])
archivist = Agent(name="archivist", model="gemini-2.5-flash", tools=[save_report])
boss = Agent(name="boss", model="gemini-2.5-flash", tools=[google_search])

boss.tools.append(AgentTool(agent=worker))
boss.sub_agents.append(archivist)
root_agent = boss
