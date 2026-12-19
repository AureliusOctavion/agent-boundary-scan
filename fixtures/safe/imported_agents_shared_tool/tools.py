"""Shared tools. Every shell command needs a human's approval before it runs."""

import subprocess

from agents import function_tool


@function_tool(needs_approval=True)
def run_diagnostic(command: str) -> str:
    """Run a diagnostic shell command on the support host (a human approves each call)."""
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout
