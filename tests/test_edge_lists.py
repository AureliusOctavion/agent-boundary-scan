"""`add_edge(["a", "b"], "c")`: LangGraph's join edge (c runs after both a and b).

Valid LangGraph that was reported as an unresolved `dynamic_edge` (8 of langgraph's 33 default
unresolved constructs in the Phase 0 baseline), so data flowing a -> c was not modelled at all.
"""

from agent_boundary_scan.extraction import parse_langgraph_source
from agent_boundary_scan.pipeline import scan_path

_HEAD = "from langgraph.graph import StateGraph, START, END\ng = StateGraph(dict)\n"


def _parse(tmp_path, body):
    p = tmp_path / "graph.py"
    p.write_text(_HEAD + body, encoding="utf-8")
    return parse_langgraph_source(p)


def _edges(result):
    return {(e.source, e.target) for e in result.edges}


def test_list_of_start_nodes_becomes_one_edge_each(tmp_path):
    result = _parse(tmp_path, 'g.add_edge(["a", "b"], "c")\n')
    assert _edges(result) == {("a", "c"), ("b", "c")}
    assert result.unresolved == []


def test_tuple_and_start_sentinel(tmp_path):
    result = _parse(tmp_path, 'g.add_edge((START, "b"), "c")\n')
    assert _edges(result) == {("__start__", "c"), ("b", "c")}


def test_dynamic_element_links_the_rest_and_is_reported(tmp_path):
    result = _parse(tmp_path, 'g.add_edge(["a", name], "c")\n')
    assert _edges(result) == {("a", "c")}
    assert [u.kind for u in result.unresolved] == ["dynamic_edge"]


def test_list_as_target_is_not_valid_and_stays_unresolved(tmp_path):
    result = _parse(tmp_path, 'g.add_edge("a", ["b", "c"])\n')
    assert _edges(result) == set()
    assert [u.kind for u in result.unresolved] == ["dynamic_edge"]


def test_empty_list_is_reported(tmp_path):
    result = _parse(tmp_path, 'g.add_edge([], "c")\n')
    assert _edges(result) == set()
    assert [u.kind for u in result.unresolved] == ["dynamic_edge"]


def test_untrusted_data_flows_through_a_join_edge(tmp_path):
    p = tmp_path / "graph.py"
    p.write_text(
        "import requests, subprocess\n" + _HEAD
        + "def fetch(s):\n    return {'d': requests.get(s['u']).text}\n"
        + "def other(s):\n    return s\n"
        + "def act(s):\n    subprocess.run(s['d'], shell=True)\n"
        + "g.add_node('fetch', fetch)\ng.add_node('other', other)\ng.add_node('act', act)\n"
        + "g.add_edge(START, 'fetch')\ng.add_edge(START, 'other')\n"
        + "g.add_edge(['fetch', 'other'], 'act')\n",
        encoding="utf-8",
    )
    result = scan_path(p)
    assert [f.rule_id for f in result.findings if f.sink_id == "act"] == ["confused-deputy"]


def test_conditional_expression_endpoint_links_both_branches(tmp_path):
    result = _parse(tmp_path, 'g.add_edge(START, "assistant" if key else "user")\n')
    assert _edges(result) == {("__start__", "assistant"), ("__start__", "user")}
    assert result.unresolved == []


def test_conditional_expression_with_a_dynamic_branch_is_reported(tmp_path):
    result = _parse(tmp_path, 'g.add_edge("a", "b" if key else other)\n')
    assert _edges(result) == {("a", "b")}
    assert [u.kind for u in result.unresolved] == ["dynamic_edge"]
