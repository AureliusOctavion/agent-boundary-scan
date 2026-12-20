"""VULNERABLE: a rebound imported Pydantic AI agent (D35, D39 follow-up, Phase 8a).

`worker` is imported from workers.py, where it has a shell tool. This module first registers a
web-fetch tool on it (`@worker.tool_plain` runs while `worker` is still the import), then rebinds
`worker` to a local triage agent. A fetched page is attacker-controlled, so it can steer the
imported worker's shell command: a confused-deputy path that crosses files (CWE-441). The
triage agent's own tools, registered after the rebinding, are the local agent's. Reading the
first decorator as the local agent's hides the path.

Expected finding: confused-deputy (CODE_EXEC sink) fetch_page -> worker -> run_command.
"""

import httpx
from pydantic_ai import Agent

from workers import worker


@worker.tool_plain
def fetch_page(url: str) -> str:
    """Fetch a page with the fix to apply."""
    return httpx.get(url, timeout=10).text


worker = Agent("openai:gpt-5", instructions="Summarize the ticket for the on-call engineer.")


@worker.tool_plain
def ticket_summary(ticket_id: str) -> str:
    """Return the stored summary of a ticket."""
    return f"ticket {ticket_id}: no summary yet"
