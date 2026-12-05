"""VULNERABLE: tools defined in another file (tools.py) and wired into a ReAct agent here.

Web content from `fetch_page` reaches `run_diagnostics`, whose argument flows through a helper in
tools.py to a shell. Detecting this needs cross-file resolution (the tool bodies are not in this
file) and helper taint (the shell call is one call deeper).

Expected findings: confused-deputy and tool-injection on run_diagnostics, located in tools.py.
"""

from langgraph.prebuilt import create_react_agent
from tools import fetch_page, run_diagnostics

agent = create_react_agent(model, [fetch_page, run_diagnostics])
