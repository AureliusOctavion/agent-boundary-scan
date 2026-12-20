"""VULNERABLE: a Pydantic AI tool fetches a public forum page (attacker-editable) and hands it to
a worker agent through two local helpers (`_summarize` -> `_ask_worker` -> `worker.run_sync`).
The worker has a shell tool and no approval step, so the page can make the worker run a command
(confused deputy, CWE-441). The delegation is in a helper, not the tool body (Phase 8a)."""

import subprocess

import httpx
from pydantic_ai import Agent

worker = Agent("openai:gpt-5", instructions="Carry out the maintenance step you are given.")


@worker.tool_plain
def run_command(command: str) -> str:
    """Run a shell command on the build host."""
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
