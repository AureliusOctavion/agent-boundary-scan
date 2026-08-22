"""Real-corpus benchmark harness.

Shallow-clones real open-source agent-framework repositories and runs the scanner over each, to
measure behavior on code the author did NOT write (generalization) and at scale (robustness). This
is stronger objective evidence than the in-repo fixtures, whose author wrote both code and tests.

Usage:
    python benchmark/benchmark.py                 # default curated repo set
    python benchmark/benchmark.py owner/repo ...  # custom repos

Reports, per repo: files scanned, findings by rule, crashes (tracebacks), and elapsed time.
Requires `git` on PATH and the package installed (`pip install -e .`).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

DEFAULT_REPOS = [
    "openai/openai-agents-python",   # OpenAI Agents SDK
    "crewAIInc/crewAI",              # CrewAI
    "crewAIInc/crewAI-examples",     # real CrewAI crews
    "langchain-ai/langgraph",        # LangGraph
    "modelcontextprotocol/servers",  # real MCP server implementations
]


def _clone(repo: str, dest: Path) -> Path | None:
    target = dest / repo.split("/")[-1]
    if target.exists():
        return target
    proc = subprocess.run(
        ["git", "clone", "--depth", "1", "-q", f"https://github.com/{repo}.git", str(target)],
        capture_output=True,
        text=True,
    )
    return target if proc.returncode == 0 else None


def _scan(path: Path) -> tuple[dict, int, bool, float]:
    start = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-m", "agent_boundary_scan.cli", "scan", str(path), "-f", "json"],
        capture_output=True,
        text=True,
    )
    elapsed = time.monotonic() - start
    crashed = "Traceback" in proc.stderr
    try:
        report = json.loads(proc.stdout)
    except json.JSONDecodeError:
        report = {"summary": {"files_scanned": 0, "findings": 0}, "findings": []}
    return report, proc.returncode, crashed, elapsed


def main(repos: list[str]) -> None:
    with tempfile.TemporaryDirectory(prefix="abs-bench-") as tmp:
        dest = Path(tmp)
        for repo in repos:
            print(f"\n{'=' * 60}\n{repo}")
            path = _clone(repo, dest)
            if path is None:
                print("  clone FAILED")
                continue
            report, code, crashed, elapsed = _scan(path)
            summary = report["summary"]
            by_rule = Counter(f["rule_id"] for f in report["findings"])
            print(f"  files_scanned : {summary['files_scanned']}")
            print(f"  findings      : {summary['findings']}  {dict(by_rule)}")
            print(f"  crashed       : {crashed}")
            print(f"  elapsed       : {elapsed:.1f}s  (exit {code})")


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT_REPOS)
