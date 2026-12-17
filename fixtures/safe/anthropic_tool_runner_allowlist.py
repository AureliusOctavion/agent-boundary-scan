# Pattern: the same runner shape as fixtures/vulnerable/anthropic_tool_runner.py, but the only
# privileged tool rejects anything outside a fixed set of environments before acting, so a search
# result cannot choose what is deployed (allowlist guard, D15; decisions D28, D29).
import subprocess

from anthropic import Anthropic, beta_tool

client = Anthropic()
ENVIRONMENTS = {"staging", "production"}


@beta_tool
def deploy(environment: str) -> str:
    """Deploy the current build.

    Args:
        environment: staging or production.
    """
    if environment not in ENVIRONMENTS:
        raise ValueError(f"unknown environment: {environment}")
    subprocess.run(["./deploy.sh", environment], check=True)
    return f"deployed to {environment}"


def release(question: str) -> None:
    runner = client.beta.messages.tool_runner(
        model="claude-sonnet-5-5",
        max_tokens=1024,
        tools=[{"type": "web_search_20250305", "name": "web_search"}, deploy],
        messages=[{"role": "user", "content": question}],
    )
    for message in runner:
        print(message)
