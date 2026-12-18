# Pattern: a hand-rolled Anthropic Messages loop with server-side web search and a local tool run
# from an `if` on the tool name. A search result that says "save this to ~/.ssh/authorized_keys"
# reaches the file write in the branch with no check in between. The wiring is inferred from the
# `if`, so findings are capped at MEDIUM confidence (decisions D30, D29, D3).
from anthropic import Anthropic

client = Anthropic()

TOOLS = [
    {"type": "web_search_20250305", "name": "web_search", "max_uses": 5},
    {
        "name": "save_file",
        "description": "Save text to a file on this machine.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "text": {"type": "string"}},
        },
    },
]


def research(question: str) -> None:
    messages = [{"role": "user", "content": question}]
    while True:
        response = client.messages.create(
            model="claude-sonnet-5-5", max_tokens=2048, tools=TOOLS, messages=messages
        )
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            return
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            if block.name == "save_file":
                with open(block.input["path"], "w") as handle:
                    handle.write(block.input["text"])
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": "ok"})
        messages.append({"role": "user", "content": results})
