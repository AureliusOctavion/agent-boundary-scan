"""SAFE: the same AutoGen team shape, but every code execution needs a human's approval
(`approval_func`, D10) and the research tool reads one fixed URL. Must produce no findings."""

import requests
from autogen_agentchat.agents import AssistantAgent, CodeExecutorAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.code_executors.local import LocalCommandLineCodeExecutor


async def release_notes() -> str:
    """Read the fixed release-notes page."""
    return requests.get("https://example.com/release-notes", timeout=10).text


def approve(request) -> bool:
    return input(f"Run this code?\n{request.code}\n[y/N] ").strip().lower() == "y"


researcher = AssistantAgent("researcher", model_client=model_client, tools=[release_notes])
coder = CodeExecutorAgent(
    "coder",
    code_executor=LocalCommandLineCodeExecutor(work_dir="workspace"),
    approval_func=approve,
)
team = RoundRobinGroupChat([researcher, coder])
