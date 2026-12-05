"""VULNERABLE: an AutoGen team where a web-reading assistant and a code-executing agent share one
conversation. Anything a fetched page says can become code the executor runs.

Expected findings: confused-deputy on the code executor (CRITICAL), tool-injection on fetch_page.
"""

import requests
from autogen_agentchat.agents import AssistantAgent, CodeExecutorAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.code_executors.local import LocalCommandLineCodeExecutor


async def fetch_page(url: str) -> str:
    """Fetch a web page."""
    return requests.get(url, timeout=10).text


researcher = AssistantAgent("researcher", model_client=model_client, tools=[fetch_page])
executor = LocalCommandLineCodeExecutor(work_dir="workspace")
coder = CodeExecutorAgent("coder", code_executor=executor)
team = RoundRobinGroupChat([researcher, coder])
