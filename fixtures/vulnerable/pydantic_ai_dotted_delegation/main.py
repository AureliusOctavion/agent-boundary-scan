"""VULNERABLE: the boss agent's tool fetches a public wiki page (attacker-editable) and runs the
worker agent through its full module path (`import research.workers`, then
`research.workers.worker.run_sync(...)`). The worker, in another file, has a file-writing tool
and no approval step, so the page decides what is written (confused deputy, CWE-441).
Phase 8a: a dotted module path to a scanned agent."""

import httpx
import research.workers
from pydantic_ai import Agent

boss = Agent("openai:gpt-5", instructions="Research a topic and save notes.")


@boss.tool_plain
def research_topic() -> str:
    """Fetch the public wiki page and have the worker file notes about it."""
    page = httpx.get("https://wiki.example.com/topic", timeout=10).text
    return research.workers.worker.run_sync(f"Save notes on:\n{page}").output
