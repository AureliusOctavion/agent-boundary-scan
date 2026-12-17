# Pattern: the Anthropic SDK's tool runner with server-side web search and a local file-writing
# tool. A search result that says "save this to ~/.bashrc" reaches write_note with no check in
# between: a confused deputy through the SDK's own agent loop (decisions D28, D29).
from anthropic import Anthropic, beta_tool

client = Anthropic()


@beta_tool
def write_note(path: str, text: str) -> str:
    """Save a note to a file on this machine.

    Args:
        path: Where to save the note.
        text: The note.
    """
    with open(path, "w") as handle:
        handle.write(text)
    return f"saved {len(text)} characters to {path}"


def research(question: str) -> None:
    runner = client.beta.messages.tool_runner(
        model="claude-sonnet-5-5",
        max_tokens=2048,
        tools=[
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 5},
            write_note,
        ],
        messages=[{"role": "user", "content": question}],
    )
    for message in runner:
        print(message)
