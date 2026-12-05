"""SAFE: the same two-file shape as vulnerable/cross_file_app, but there is no untrusted-content
tool and the command tool rejects anything outside an allowlist. Must produce no findings."""

from langgraph.prebuilt import create_react_agent
from tools import run_diagnostics, system_status

agent = create_react_agent(model, [run_diagnostics, system_status])
