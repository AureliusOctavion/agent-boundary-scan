"""Tools module of a two-file app (see agent.py): the command tool only runs allowlisted commands
and rejects anything else, a deterministic validator that is a trust boundary (DESIGN.md §3)."""

import subprocess

ALLOWED = {"uptime", "df -h", "free -m"}


def run_diagnostics(command: str) -> str:
    """Run one of a fixed set of diagnostic commands."""
    if command not in ALLOWED:
        raise ValueError(f"command not allowed: {command!r}")
    return subprocess.run(command.split(), capture_output=True, text=True).stdout


def system_status() -> str:
    """Report the current status (fixed command, no input)."""
    return subprocess.run(["uptime"], capture_output=True, text=True).stdout
