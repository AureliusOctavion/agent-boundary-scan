"""The worker agent: writes whatever file it is told to (no approval step)."""

from pydantic_ai import Agent

worker = Agent("openai:gpt-5", instructions="Write the notes file you are asked for.")


@worker.tool_plain
def write_notes(path: str, content: str) -> str:
    """Write `content` to the file at `path`."""
    with open(path, "w") as handle:
        handle.write(content)
    return f"wrote {path}"
