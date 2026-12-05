"""Each `.py` file is read and parsed once and shared by all framework parsers (review item 5);
parsers that share a constructor name only run on modules importing their framework (item 6)."""

import ast

from agent_boundary_scan import extraction
from agent_boundary_scan.extraction import PYTHON_PARSERS, parse_python_source


def test_file_is_parsed_exactly_once(tmp_path, monkeypatch):
    p = tmp_path / "graph.py"
    p.write_text("from langgraph.graph import StateGraph\ng = StateGraph(dict)\n", encoding="utf-8")
    calls = []
    real = ast.parse
    monkeypatch.setattr(ast, "parse", lambda *a, **k: calls.append(1) or real(*a, **k))
    parse_python_source(p)
    assert len(calls) == 1


def test_gated_parsers_skip_modules_without_their_import(tmp_path, monkeypatch):
    p = tmp_path / "crew.py"
    p.write_text(
        "from crewai import Agent\na = Agent(role='r', goal='g', backstory='b', tools=[])\n",
        encoding="utf-8",
    )
    ran = []
    patched = tuple(
        entry.__class__(entry.name, (lambda e: lambda m: ran.append(e.name) or e.parse(m))(entry),
                        entry.gate)
        for entry in PYTHON_PARSERS
    )
    monkeypatch.setattr(extraction, "PYTHON_PARSERS", patched)
    parse_python_source(p)
    assert "crewai" in ran and "openai_agents" not in ran


def test_every_parser_with_a_shared_constructor_is_gated():
    gated = {e.name for e in PYTHON_PARSERS if e.gate is not None}
    assert {"openai_agents", "crewai"} <= gated


def test_a_gap_seen_by_two_parsers_is_reported_once(tmp_path):
    # Both the LangGraph and OpenAI Agents parsers scan `deep` (a tool of each); the helper-budget
    # gap must appear once.
    helpers = "\n".join(f"def h{i}(x):\n    return h{i + 1}(x)" for i in range(110))
    p = tmp_path / "app.py"
    p.write_text(
        "from agents import Agent\nfrom langgraph.prebuilt import create_react_agent\n"
        f"{helpers}\ndef deep(c):\n    return h0(c)\n"
        "a = Agent(name='a', tools=[deep])\nb = create_react_agent(model, [deep])\n",
        encoding="utf-8",
    )
    kinds = [u.kind for u in parse_python_source(p).unresolved]
    assert kinds.count("analysis_limit") == 1
