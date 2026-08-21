"""SAFE — a standard ReAct agent whose agent<->tools loop must NOT be flagged as a delegation cycle.

The `assistant <-> tools` loop is the normal ReAct pattern, not agent-to-agent delegation. The
tools are read-only and there is no untrusted source, so the graph is clean: no cyclic-delegation
finding and no source->sink finding.
"""

from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode


def get_forecast(city):
    return weather_api.forecast(city)


def get_profile(user_id):
    return db.get_profile(user_id)


def assistant(state):
    return {"messages": model.invoke(state["messages"])}


builder = StateGraph(dict)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode([get_forecast, get_profile]))
builder.add_edge(START, "assistant")
builder.add_edge("assistant", "tools")
builder.add_edge("tools", "assistant")
builder.add_edge("assistant", END)
graph = builder.compile()
