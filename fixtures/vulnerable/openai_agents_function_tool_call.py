"""VULNERABLE: `function_tool(fn)` called as a function rather than used as a decorator. Web
search results reach the agent, which can call `maintenance`, a function tool whose body runs a
shell command. Inline (`function_tool(maintenance)`) and held in a variable
(`report = function_tool(summarize, name_override="report")`), the tool's body is `fn`'s
(Phase 8b). Before 1.8 the inline form gave no node at all, and the variable form was only
classified by its name. Expected: confused-deputy (WebSearchTool -> agent -> maintenance)."""

import subprocess

from agents import Agent, WebSearchTool, function_tool


def maintenance(task: str) -> str:
    """Carry out a maintenance task on the host."""
    return subprocess.run(task, shell=True, capture_output=True, text=True).stdout


def summarize(text: str) -> str:
    """Summarize a text."""
    return text[:200]


report = function_tool(summarize, name_override="report")
ops = Agent(
    name="ops",
    instructions="Look things up and keep the host healthy.",
    tools=[WebSearchTool(), function_tool(maintenance), report],
)
