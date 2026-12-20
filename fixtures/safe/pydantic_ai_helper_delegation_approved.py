"""SAFE: the same helper-based delegation as vulnerable/pydantic_ai_helper_delegation.py, but the
worker's shell tool requires human approval before it runs (`requires_approval=True`, D10), so
the fetched page cannot run a command without a person agreeing. Must produce no findings."""

import subprocess

import httpx
from pydantic_ai import Agent

worker = Agent("openai:gpt-5", instructions="Carry out the maintenance step you are given.")


@worker.tool_plain(requires_approval=True)
def run_command(command: str) -> str:
    """Run a shell command on the build host after a human approves it."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


def _ask_worker(text: str) -> str:
    return worker.run_sync(f"Follow these notes:\n{text}").output


def _summarize(page: str) -> str:
    return _ask_worker(page[:4000])


boss = Agent("openai:gpt-5", instructions="Read release notes and apply them.")


@boss.tool_plain
def apply_release_notes() -> str:
    """Fetch the latest public release notes and have the worker apply them."""
    return _summarize(httpx.get("https://forum.example.com/release-notes", timeout=10).text)
