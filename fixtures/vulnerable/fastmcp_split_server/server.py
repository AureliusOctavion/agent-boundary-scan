"""One FastMCP server whose tools are registered in two other files (decision D17).

Neither file is dangerous on its own terms alone: web.py fetches pages, admin.py reads an API key.
Exposed to one client session, they form a lethal trifecta: untrusted page content can steer the
model into reading the key and sending it out through fetch_page.
"""

from mcp.server.fastmcp import FastMCP

from .admin import register_admin

mcp: FastMCP = FastMCP("ops")  # annotated: FastMCP tools on it were missed before 1.4
register_admin(mcp)

from . import web  # noqa: E402,F401  (registers its tools on import)
