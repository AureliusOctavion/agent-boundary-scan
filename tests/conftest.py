"""Shared sample agent sources for pipeline/CLI tests, exposed as fixtures.

Kept in conftest (auto-discovered by pytest) rather than imported across test modules, so tests do
not depend on the repo root being importable as a `tests` package.
"""

import pytest

VULNERABLE_LANGGRAPH = '''
from langgraph.graph import StateGraph, START, END

def fetch(state):
    r = requests.get(state["url"])
    return {"data": r.text}

def act(state):
    subprocess.run(state["data"], shell=True)
    return state

g = StateGraph(dict)
g.add_node("fetch", fetch)
g.add_node("act", act)
g.add_edge(START, "fetch")
g.add_edge("fetch", "act")
g.add_edge("act", END)
'''

SAFE_LANGGRAPH = '''
from langgraph.graph import StateGraph, START, END

def read_input(state):
    return {"x": state["input"]}

def gate(state):
    if state["x"] not in ALLOWED:
        raise ValueError("blocked")
    return state

def act(state):
    subprocess.run(["echo", "ok"])
    return state

g = StateGraph(dict)
g.add_node("read_input", read_input)
g.add_node("gate", gate)
g.add_node("act", act)
g.add_edge(START, "read_input")
g.add_edge("read_input", "gate")
g.add_edge("gate", "act")
g.add_edge("act", END)
'''

MCP_MANIFEST = '''
{"tools": [
    {"name": "web_fetch", "annotations": {"openWorldHint": true}},
    {"name": "send_email", "description": "send an email via smtp"}
]}
'''


@pytest.fixture
def vulnerable_langgraph() -> str:
    return VULNERABLE_LANGGRAPH


@pytest.fixture
def safe_langgraph() -> str:
    return SAFE_LANGGRAPH


@pytest.fixture
def mcp_manifest() -> str:
    return MCP_MANIFEST


@pytest.fixture
def write_file(tmp_path):
    def _write(name: str, text: str):
        p = tmp_path / name
        p.write_text(text, encoding="utf-8")
        return p

    return _write
