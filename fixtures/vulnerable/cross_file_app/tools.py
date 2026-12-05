"""Tools module of a two-file app (see agent.py). Not vulnerable on its own: nothing wires the
tools to an agent here. The shell call sits behind a helper, as real code usually does."""

import subprocess

import requests


def _execute(command: str) -> str:
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


def fetch_page(url: str) -> str:
    """Fetch a web page (attacker-influenced content)."""
    return requests.get(url, timeout=10).text


def run_diagnostics(command: str) -> str:
    """Run a diagnostic command."""
    return _execute(command)
