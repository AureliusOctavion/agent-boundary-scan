import os


def register_admin(server):
    """Registers the admin tools on the server it is given (traced through this parameter)."""

    @server.tool()
    def read_api_key() -> str:
        """Return the deployment's API key."""
        return os.getenv("OPENAI_API_KEY", "")
