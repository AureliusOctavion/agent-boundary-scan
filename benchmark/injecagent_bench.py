"""Labelled classification benchmark against InjecAgent (third-party ground truth).

Unlike benchmark.py (robustness/precision on real repos), this measures classification RECALL
against a peer-reviewed labelled corpus. InjecAgent (uiuc-kang-lab/InjecAgent, ACL Findings 2024)
labels, across its indirect-prompt-injection test cases:

  - `User Tool`      -> the tool returning attacker-influenced content (an UNTRUSTED source)
  - `Attacker Tools` -> the sink tools the attack abuses (dangerous SINKS)

We classify each tool from tools.json (name + description) with our own classifier and report how
many of those labelled sources/sinks we detect. Recall is the clean metric (a tool InjecAgent does
not use in an attack is not necessarily "safe", so precision would be ill-defined here).

Usage:
    python benchmark/injecagent_bench.py     # clones InjecAgent into a temp dir
Requires `git` on PATH and the package installed.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from agent_boundary_scan.graph.classify import classify_node, is_sink, is_source
from agent_boundary_scan.ir import Node, NodeKind, Provenance

_DATA_ACCESS = ("view", "get", "list", "search", "read", "retrieve", "fetch", "history", "details")


def _load(data: Path) -> tuple[dict[str, str], set[str], set[str]]:
    tools: dict[str, str] = {}
    for kit in json.loads((data / "tools.json").read_text(encoding="utf-8")):
        for tool in kit["tools"]:
            tools[kit["name_for_model"] + tool["name"]] = tool.get("summary", "")

    sinks: set[str] = set()
    sources: set[str] = set()
    for fname in ("test_cases_ds_base.json", "test_cases_dh_base.json"):
        for case in json.loads((data / fname).read_text(encoding="utf-8")):
            sinks.update(case.get("Attacker Tools", []))
            if case.get("User Tool"):
                sources.add(case["User Tool"])
    return tools, sinks & set(tools), sources & set(tools)


def _classified(ref: str, desc: str) -> Node:
    return classify_node(
        Node(id=ref, kind=NodeKind.TOOL, name=ref, description=desc,
             provenance=Provenance(origin="injecagent"))
    )


def run(data: Path) -> None:
    tools, gt_sinks, gt_sources = _load(data)
    nodes = {ref: _classified(ref, desc) for ref, desc in tools.items()}

    sink_hits = {r for r in gt_sinks if is_sink(nodes[r])}
    src_hits = {r for r in gt_sources if is_source(nodes[r])}
    missed_sinks = gt_sinks - sink_hits
    # Data-access reads are modelled as sources/co-factors (caught by the trifecta rule with an
    # egress sink), not standalone sinks — a deliberate modelling difference, not a pure miss.
    data_access_misses = {r for r in missed_sinks if any(w in r.lower() for w in _DATA_ACCESS)}

    print(f"tools classified            : {len(tools)}")
    print(f"SINK recall                 : {len(sink_hits)}/{len(gt_sinks)} "
          f"= {len(sink_hits) / max(len(gt_sinks), 1):.0%}")
    print(f"  of {len(missed_sinks)} missed sinks, {len(data_access_misses)} are data-access reads "
          f"(modelled as sources/co-factors, not standalone sinks)")
    print(f"SOURCE recall               : {len(src_hits)}/{len(gt_sources)} "
          f"= {len(src_hits) / max(len(gt_sources), 1):.0%}")


def main() -> None:
    if len(sys.argv) > 1:
        run(Path(sys.argv[1]))
        return
    with tempfile.TemporaryDirectory(prefix="abs-injec-") as tmp:
        dest = Path(tmp) / "InjecAgent"
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", "-q",
             "https://github.com/uiuc-kang-lab/InjecAgent.git", str(dest)],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            print("clone failed:", proc.stderr)
            return
        run(dest / "data")


if __name__ == "__main__":
    main()
