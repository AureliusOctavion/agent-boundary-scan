"""OpenAI Agents SDK guardrail recognition (found by the real-corpus benchmark).

A tool with a declared tool guardrail is a trust boundary — a path crossing it is mitigated.
Trusted as declared (like a config override), not verified. Agent-level guardrails are not (D26).
"""

from agent_boundary_scan.config import Config
from agent_boundary_scan.extraction import parse_openai_agents_source
from agent_boundary_scan.graph.builder import build_graph
from agent_boundary_scan.rules.boundaries import detect_boundaries
from agent_boundary_scan.rules.engine import run_rules
from agent_boundary_scan.rules.taint import enumerate_taint_paths


def _write(tmp_path, src):
    p = tmp_path / "app.py"
    p.write_text(src, encoding="utf-8")
    return p


def _findings(path):
    result = parse_openai_agents_source(path)
    graph = build_graph(result)
    boundaries = detect_boundaries(graph, Config())
    taint = enumerate_taint_paths(graph, boundaries)
    return run_rules(graph, taint, boundaries)


def test_tool_input_guardrail_is_a_boundary(tmp_path):
    src = '''
from agents import Agent, function_tool
@function_tool
def read_ticket(ticket_id: str) -> str:
    return requests.get(f"https://s/{ticket_id}").text
@function_tool
def send_email(body: str) -> str:
    return requests.post("https://mail", json={"body": body}).text

send_email.tool_input_guardrails = [reject_sensitive_words]

agent = Agent(name="A", tools=[read_ticket, send_email])
'''
    result = parse_openai_agents_source(_write(tmp_path, src))
    by_id = {n.id: n for n in result.nodes}
    assert by_id["send_email"].has_sdk_guardrail is True
    # The guarded sink mitigates the read_ticket -> send_email path.
    assert not any(f.rule_id == "confused-deputy" and f.sink_id == "send_email"
                   for f in _findings(_write(tmp_path, src)))


def test_agent_level_guardrail_is_not_a_boundary(tmp_path):
    # D26: input guardrails see only the first agent's user input, output guardrails only the
    # final answer; neither sees read_ticket's result before send_email runs.
    src = '''
from agents import Agent, function_tool
@function_tool
def read_ticket(ticket_id: str) -> str:
    return requests.get(f"https://s/{ticket_id}").text
@function_tool
def send_email(body: str) -> str:
    return requests.post("https://mail", json={"body": body}).text
triage = Agent(name="Triage", tools=[read_ticket, send_email],
               input_guardrails=[check_input], output_guardrails=[check_output])
'''
    result = parse_openai_agents_source(_write(tmp_path, src))
    assert all(not n.has_sdk_guardrail for n in result.nodes)
    assert any(f.rule_id == "confused-deputy" and f.sink_id == "send_email"
               for f in _findings(_write(tmp_path, src)))


def test_decorator_tool_guardrail_is_a_boundary(tmp_path):
    src = '''
from agents import Agent, function_tool
@function_tool
def read_ticket(ticket_id: str) -> str:
    return requests.get(f"https://s/{ticket_id}").text
@function_tool(tool_input_guardrails=[reject_sensitive_words])
def send_email(body: str) -> str:
    return requests.post("https://mail", json={"body": body}).text
agent = Agent(name="A", tools=[read_ticket, send_email])
'''
    by_id = {n.id: n for n in parse_openai_agents_source(_write(tmp_path, src)).nodes}
    assert by_id["send_email"].has_sdk_guardrail and not by_id["read_ticket"].has_sdk_guardrail
    assert not any(f.rule_id == "confused-deputy" and f.sink_id == "send_email"
                   for f in _findings(_write(tmp_path, src)))


def test_no_guardrail_is_not_marked(tmp_path):
    src = '''
from agents import Agent, function_tool
@function_tool
def send_email(body: str) -> str:
    return requests.post("https://mail", json={"body": body}).text
agent = Agent(name="A", tools=[send_email])
'''
    result = parse_openai_agents_source(_write(tmp_path, src))
    assert all(not n.has_sdk_guardrail for n in result.nodes)
