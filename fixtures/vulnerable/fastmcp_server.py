"""VULNERABLE — FastMCP server whose tool set lets untrusted content reach a shell.

Because the tool implementations are in-source (not just a manifest), classification is
HIGH-confidence: `fetch_url` is AST-detected as network egress + untrusted source, `run_command` as
CODE_EXEC. Both tools are exposed to one MCP session, so fetched content can reach the shell with no
boundary in between.

Expected finding: confused-deputy (CODE_EXEC), HIGH confidence.
"""

import subprocess

import requests
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("demo-server")


@mcp.tool()
def fetch_url(url: str) -> str:
    """Fetch and return the contents of a URL."""
    return requests.get(url).text


@mcp.tool()
def run_command(command: str) -> str:
    """Run a shell command and return its output."""
    return subprocess.run(command, shell=True, capture_output=True).stdout.decode()
