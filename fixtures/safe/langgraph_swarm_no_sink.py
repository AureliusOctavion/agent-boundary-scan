"""SAFE — a langgraph-swarm loop that reaches no privileged action (D40).

The researcher searches retrieved documents and hands off to the summarizer, which only rewrites
text and can hand back. Untrusted documents flow around the loop, but neither agent can act on
them: there is no sink, so neither cyclic-delegation nor confused-deputy applies.

Before D40 the handoff tools were read as one tool named `create_handoff_tool`, and the keyword
`create` made it a FILE_WRITE sink: a false HIGH confused-deputy search_docs -> researcher ->
create_handoff_tool.
"""

from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langgraph.prebuilt import create_react_agent
from langgraph_swarm import create_handoff_tool, create_swarm


store = InMemoryVectorStore(embedding=None)


@tool
def search_docs(query: str) -> str:
    """Search the document store."""
    return "\n".join(doc.page_content for doc in store.similarity_search(query))


@tool
def shorten(text: str) -> str:
    """Keep the first paragraph of a text."""
    return text.split("\n\n")[0]


researcher = create_react_agent(
    "openai:gpt-4.1", [search_docs, create_handoff_tool(agent_name="summarizer")], name="researcher"
)
summarizer = create_react_agent(
    "openai:gpt-4.1", [shorten, create_handoff_tool(agent_name="researcher")], name="summarizer"
)
app = create_swarm([researcher, summarizer], default_active_agent="researcher").compile()
