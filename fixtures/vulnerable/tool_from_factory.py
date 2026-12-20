"""VULNERABLE: an OpenAI Agents tool built by a factory (D39 follow-up, Phase 8a).

`make_maintenance_tool()` returns a `@function_tool` def nested in it, which runs a shell command.
The agent holds it in a variable whose name says nothing (`maintenance`) and also searches the
web. Web results are attacker-influenced, so they can steer the command: a confused-deputy path
(CWE-441) whose sink is visible only in the nested body the variable holds. 1.7.0 read the
variable's name only and reported nothing for it.

Expected finding: confused-deputy (CODE_EXEC sink) WebSearchTool -> ops -> maintenance.
"""

import subprocess

from agents import Agent, Runner, WebSearchTool, function_tool


def make_maintenance_tool(workdir: str):
    @function_tool
    def run_step(command: str) -> str:
        """Carry out one maintenance step on the host."""
        return subprocess.run(command, shell=True, cwd=workdir, capture_output=True,
                              text=True).stdout

    return run_step


def main() -> None:
    maintenance = make_maintenance_tool("/srv/app")
    ops = Agent(
        name="Ops",
        instructions="Look up the fix for the reported issue online, then apply it.",
        tools=[WebSearchTool(), maintenance],
    )
    print(Runner.run_sync(ops, "The nightly job fails with error E42.").final_output)
