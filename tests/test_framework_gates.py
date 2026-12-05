"""Every parser runs only on its own framework's files (roadmap Phase 2 gate).

`Agent(...)` is a constructor in the OpenAI Agents SDK, CrewAI, Pydantic AI and Google ADK. A
parser that claims another framework's `Agent` produces a wrong graph (first parser wins on the
merged node id). Each sample below must be parsed by exactly its own framework. The collision cases
mirror real projects: an ADK or Pydantic AI app that also imports its own local `agents` package.
"""

import pytest

from agent_boundary_scan.extraction import parse_python_source

SAMPLES = {
    "langgraph": "from langgraph.graph import StateGraph\n"
                 "def a(s):\n    return s\ng = StateGraph(dict)\ng.add_node('a', a)\n",
    "mcp": "from mcp.server.fastmcp import FastMCP\nmcp = FastMCP('s')\n"
           "@mcp.tool()\ndef t(x: str) -> str:\n    return x\n",
    "openai_agents": "from agents import Agent\ndef t(x):\n    return x\n"
                     "a = Agent(name='a', tools=[t])\n",
    "crewai": "from crewai import Agent\ndef t(x):\n    return x\n"
              "a = Agent(role='r', goal='g', backstory='b', tools=[t])\n",
    "pydantic_ai": "from pydantic_ai import Agent\ndef t(x):\n    return x\n"
                   "a = Agent('openai:gpt-5', tools=[t])\n",
    "autogen": "from autogen_agentchat.agents import AssistantAgent\ndef t(x):\n    return x\n"
               "a = AssistantAgent('a', model_client=c, tools=[t])\n",
    "google_adk": "from google.adk.agents import Agent\ndef t(x):\n    return x\n"
                  "a = Agent(name='a', model='m', tools=[t])\n",
    # Collision cases: a local `agents` package must not switch on the OpenAI Agents parser.
    "google_adk ": "from agents.helpers import t\nfrom google.adk.agents import Agent\n"
                   "a = Agent(name='a', model='m', tools=[t])\n",
    "pydantic_ai ": "from agents import shared\nfrom pydantic_ai import Agent\n"
                    "def t(x):\n    return x\na = Agent('m', tools=[t])\n",
    "crewai ": "import agents.util\nfrom crewai import Agent\ndef t(x):\n    return x\n"
               "a = Agent(role='r', goal='g', backstory='b', tools=[t])\n",
}


@pytest.mark.parametrize("framework", sorted(SAMPLES))
def test_only_the_files_own_framework_parses_it(tmp_path, framework):
    p = tmp_path / "app.py"
    p.write_text(SAMPLES[framework], encoding="utf-8")
    result = parse_python_source(p)
    origins = {n.provenance.origin for n in result.nodes}
    assert origins == {framework.strip()}, origins


def test_openai_agents_with_module_import_still_parses(tmp_path):
    p = tmp_path / "app.py"
    p.write_text("import agents\ndef t(x):\n    return x\na = agents.Agent(name='a', tools=[t])\n",
                 encoding="utf-8")
    assert {n.provenance.origin for n in parse_python_source(p).nodes} == {"openai_agents"}
