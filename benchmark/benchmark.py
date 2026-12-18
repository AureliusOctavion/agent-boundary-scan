"""Real-corpus benchmark harness.

Shallow-clones real open-source agent-framework repositories and runs the scanner over each, to
measure behavior on code the author did NOT write (generalization) and at scale (robustness). This
is stronger objective evidence than the in-repo fixtures, whose author wrote both code and tests.

Usage:
    python benchmark/benchmark.py                       # default pinned repo set
    python benchmark/benchmark.py --include-tests       # also scan the repos' test code
    python benchmark/benchmark.py owner/repo[@sha] ...  # custom repos (unpinned = default branch)

The default set is pinned to exact commits so results are reproducible across runs and phases
(roadmap gate 6). Bump a pin deliberately, and re-record the baseline in benchmark/README.md.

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
    # OpenAI Agents SDK
    "openai/openai-agents-python@2c98a7a756b555cda601c986c1f00905b140f053",
    # CrewAI
    "crewAIInc/crewAI@dcd5f3c932c2540a717a87f0fe0f82619542a57c",
    # real CrewAI crews
    "crewAIInc/crewAI-examples@da94a91e691e1cf5b3151416bb15b5b62729bea8",
    # LangGraph
    "langchain-ai/langgraph@1947e3b58703d9a1f62db6a29af3376c44ad0c25",
    # real MCP server implementations (Python and TypeScript)
    "modelcontextprotocol/servers@b502fd9fc711de7285977396db3b8a732d1c9f64",
    # added in roadmap Phase 2
    "pydantic/pydantic-ai@e2a2da21618b51f292955c0e2e4d4014f0b78177",  # Pydantic AI
    "microsoft/autogen@8390985108cb1e3881f5f7297765758d8ad2540c",  # AutoGen AgentChat
    "google/adk-samples@14e4d8e3f5c1a1a11de3348204e1682cd84645b0",  # Google ADK samples
    # added in roadmap Phase 4a (TypeScript agent frameworks)
    "langchain-ai/langgraphjs@8169e17b2b598ff0de7820fefc0ff379c067e49e",  # LangGraph.js
    "langchain-ai/open-canvas@0310cecd51f31b3d37a52d6d1060137da3405280",  # a LangGraph.js app
    "langchain-ai/agents-from-scratch-ts@21202b5f47fb05fc1997f69e32c9074e12a6e05d",  # HITL agent
    # added in roadmap Phase 4b (Vercel AI SDK)
    "vercel/ai@56203d3e8737464c07a5b3d69897c9f56b46f284",  # the SDK and its examples
    "vercel/ai-chatbot@a8989b522fa3672a2ae52f053105e40993b36ca1",  # Next.js chat app
    "vercel-labs/ai-sdk-preview-roundtrips@9242a902cb7ba9df4d7d8eda296199a1a1102f79",  # v4 app
    # added in roadmap Phase 4c (OpenAI Agents JS)
    "openai/openai-agents-js@97669fdb9d7e6319256a5424977f76853ce8c408",  # the SDK and its examples
    "openai/openai-realtime-agents@94c9e9116b581052655cff7b756cc5e02771cda1",  # Next.js voice app
    # added in roadmap Phase 5a (SDK tool runners); the SDK repos for their examples
    "anthropics/anthropic-quickstarts@4a4224bdf0e9cfb3332167b69c90457403813625",
    "anthropics/anthropic-sdk-python@c7000d81a2ebb2c449b4b46d4aa70718e1ee5df5",
    "anthropics/anthropic-sdk-typescript@e7377450c8096f3e2783419bc7e186348ac20adb",
    "openai/openai-node@92a854a0f444b09f376afdfa7b3fff3963ce1ab7",
    "openai/openai-python@2441cae4ec82c44782dfb392c57818489028784a",
    # added in roadmap Phase 5b (hand-rolled loops): a loop built on raw chat-completions calls
    "openai/swarm@6af0b4caf37dca4526dfd98e9fbd8ce36e7eeb22",
    # added in roadmap Phase 6a: multi-file agent applications (the repos above are mostly
    # frameworks and SDKs), measured for the Phase 6 design (docs/PHASE6_DESIGN.md)
    "langchain-ai/open_deep_research@1b7d2e80db9faa586165c60e09096dbbfd483a64",
    "langchain-ai/executive-ai-assistant@758db7174223da7864feea7c9f8d1aba12923037",
    "openai/openai-cs-agents-demo@bd7bfca0f5abf50529370814c3e7c88542011925",
    "assafelovic/gpt-researcher@149aadd22b24f0cd3043d461a3591dea09e2b257",
    "langchain-ai/social-media-agent@c04b0f0d309d07dd40afafd52fd1323771bafe70",
]


def _git(*args: str) -> bool:
    return subprocess.run(["git", *args], capture_output=True, text=True).returncode == 0


def _clone(spec: str, dest: Path) -> Path | None:
    repo, _, sha = spec.partition("@")
    target = dest / repo.split("/")[-1]
    if target.exists():
        return target
    url = f"https://github.com/{repo}.git"
    if not sha:
        return target if _git("clone", "--depth", "1", "-q", url, str(target)) else None
    # Fetch exactly the pinned commit (GitHub allows fetching a reachable sha by id).
    ok = (
        _git("init", "-q", str(target))
        and _git("-C", str(target), "fetch", "--depth", "1", "-q", url, sha)
        and _git("-C", str(target), "checkout", "-q", "FETCH_HEAD")
    )
    return target if ok else None


def _scan(path: Path, include_tests: bool = False) -> tuple[dict, int, bool, float]:
    start = time.monotonic()
    extra = ["--include-tests"] if include_tests else []
    proc = subprocess.run(
        [sys.executable, "-m", "agent_boundary_scan.cli", "scan", str(path), "-f", "json", *extra],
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


def main(repos: list[str], include_tests: bool = False) -> None:
    with tempfile.TemporaryDirectory(prefix="abs-bench-") as tmp:
        dest = Path(tmp)
        for repo in repos:
            print(f"\n{'=' * 60}\n{repo}")
            path = _clone(repo, dest)
            if path is None:
                print("  clone FAILED")
                continue
            report, code, crashed, elapsed = _scan(path, include_tests)
            summary = report["summary"]
            by_rule = Counter(f["rule_id"] for f in report["findings"])
            print(f"  files_scanned : {summary['files_scanned']}")
            print(f"  findings      : {summary['findings']}  {dict(sorted(by_rule.items()))}")
            print(f"  unresolved    : {len(report.get('unresolved', []))}")
            print(f"  crashed       : {crashed}")
            print(f"  elapsed       : {elapsed:.1f}s  (exit {code})")


if __name__ == "__main__":
    args = sys.argv[1:]
    tests = "--include-tests" in args
    repos = [a for a in args if a != "--include-tests"]
    main(repos or DEFAULT_REPOS, include_tests=tests)
