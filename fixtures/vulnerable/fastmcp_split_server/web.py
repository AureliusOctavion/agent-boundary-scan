import httpx

from .server import mcp


@mcp.tool()
def fetch_page(url: str) -> str:
    """Fetch a web page and return its text."""
    return httpx.get(url).text
