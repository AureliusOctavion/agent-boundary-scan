"""VULNERABLE — a rebound imported agent (OpenAI Agents SDK, D35).

`worker` is imported from workers.py, then rebound to a front agent that searches the web and hands
off to `worker`. Python evaluates the right-hand side before it rebinds the name, so the handoff is
the imported worker, whose tool runs a shell command. Web results are attacker-influenced, so they
can steer that command: a confused-deputy path that crosses files. Reading the handoff as the new
binding would make it a self-loop and hide the path.

Expected finding: confused-deputy (CODE_EXEC sink) WebSearchTool -> front -> worker -> run_command.
"""

from agents import Agent, WebSearchTool

from workers import worker

worker = Agent(name="Front", instructions="Research, then delegate.", tools=[WebSearchTool()],
               handoffs=[worker])
