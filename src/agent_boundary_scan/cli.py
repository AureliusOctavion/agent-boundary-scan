"""Command-line entry point.

Phase 1 scaffolding only: the Typer app and the `scan` command signature exist so the
`agent-boundary-scan` console script resolves and `--help` works, but the analysis
pipeline is not wired up yet. Real behavior lands in later phases (extraction -> graph
-> rules -> reporting), per DESIGN.md §4.
"""

from __future__ import annotations

import typer

app = typer.Typer(
    name="agent-boundary-scan",
    help="Detect confused-deputy vulnerabilities in MCP and LangGraph agent graphs.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """agent-boundary-scan: static analysis for confused-deputy paths in agent graphs.

    Present so `scan` stays a subcommand (`agent-boundary-scan scan <path>`) rather than
    Typer collapsing a single-command app into the top level.
    """


@app.command()
def scan(path: str) -> None:
    """Scan a path (MCP manifest or LangGraph source) for unmitigated source->sink paths."""
    typer.echo("scan is not implemented yet (Phase 1 scaffolding). See DESIGN.md.")
    raise typer.Exit(code=0)


if __name__ == "__main__":
    app()
