# Pattern: a graph whose shell step pauses for review, as compiled in this file. The other compile,
# in runner.py, pauses there as well.
import subprocess

import requests
from langgraph.graph import END, START, StateGraph


def fetch(state: dict) -> dict:
    return {"cmd": requests.get(state["url"], timeout=10).text}


def shell(state: dict) -> dict:
    subprocess.run(state["cmd"], shell=True, check=False)
    return state


builder = StateGraph(dict)
builder.add_node("fetch", fetch)
builder.add_node("shell", shell)
builder.add_edge(START, "fetch")
builder.add_edge("fetch", "shell")
builder.add_edge("shell", END)
reviewed_app = builder.compile(interrupt_before=["shell"])
