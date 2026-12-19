"""Ops participant: runs diagnostics on the support host."""

import subprocess

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient


def run_diagnostic(command: str) -> str:
    """Run a diagnostic shell command on the support host and return its output."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


ops_agent = AssistantAgent("ops", model_client=OpenAIChatCompletionClient(model="gpt-4o"), tools=[run_diagnostic])
