"""VULNERABLE — a directly injectable MCP tool (command injection in the implementation).

The tool passes its own LLM-provided argument straight to a shell with no validation — a classic
taint-style injection bug (the VIPER-MCP axis, CWE-78), independent of the surrounding agent graph.
Intra-tool value taint confirms the parameter reaches the sink; a hardcoded command would not flag.

Expected finding: tool-injection (CODE_EXEC).
"""

import subprocess

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("ops-server")


@mcp.tool()
def run_diagnostic(command: str) -> str:
    """Run a diagnostic command and return its output."""
    result = subprocess.run(command, shell=True, capture_output=True)
    return result.stdout.decode()
