"""Command-line entry point.

`agent-boundary-scan scan <path>` runs the full pipeline (DESIGN.md §4) and renders findings as a
console table, JSON, or SARIF. Exit codes: 0 = clean (no finding at/above the fail threshold),
1 = a finding at/above the threshold was found (CI gate trips), 2 = usage/scan error.
"""

from __future__ import annotations

from pathlib import Path

import typer

from agent_boundary_scan.config import Config, load_config, load_config_file
from agent_boundary_scan.ir import Severity
from agent_boundary_scan.pipeline import scan_path
from agent_boundary_scan.reporting import FORMATS
from agent_boundary_scan.rules.scoring import severity_rank

app = typer.Typer(
    name="agent-boundary-scan",
    help="Detect confused-deputy vulnerabilities in MCP, LangGraph, OpenAI Agents, CrewAI graphs.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """agent-boundary-scan: static analysis for confused-deputy paths in agent graphs."""


@app.command()
def scan(
    path: str = typer.Argument(..., help="File (.py or .json) or directory to scan."),
    output_format: str = typer.Option(
        "console", "--format", "-f", help="console | json | sarif"
    ),
    output: str | None = typer.Option(
        None, "--output", "-o", help="Write the report to a file instead of stdout."
    ),
    fail_on: str | None = typer.Option(
        None, "--fail-on", help="Severity gate: CRITICAL | HIGH | MEDIUM | LOW (default: config)."
    ),
    config_path: str | None = typer.Option(
        None, "--config", help="Path to an .agent-boundary-scan.yml (default: next to target)."
    ),
) -> None:
    """Scan a path for unmitigated source->sink paths and other agent-boundary findings."""
    if output_format not in FORMATS:
        formats = ", ".join(FORMATS)
        typer.echo(f"error: unknown format '{output_format}' (expected: {formats})", err=True)
        raise typer.Exit(code=2)

    try:
        config = _resolve_config(path, config_path, fail_on)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    threshold = _parse_severity(config.fail_on_severity)
    if threshold is None:
        typer.echo(f"error: invalid fail-on severity '{config.fail_on_severity}'", err=True)
        raise typer.Exit(code=2)

    try:
        result = scan_path(path, config)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    rendered = FORMATS[output_format](result)
    if output:
        Path(output).write_text(rendered + "\n", encoding="utf-8")
        typer.echo(f"wrote {output_format} report to {output}", err=True)
    else:
        typer.echo(rendered)

    if _gate_tripped(result, threshold):
        raise typer.Exit(code=1)
    raise typer.Exit(code=0)


def _resolve_config(path: str, config_path: str | None, fail_on: str | None) -> Config:
    config = load_config_file(config_path) if config_path else load_config(path)
    if fail_on:
        config.fail_on_severity = fail_on.upper()
    return config


def _parse_severity(value: str) -> Severity | None:
    try:
        return Severity(value.upper())
    except ValueError:
        return None


def _gate_tripped(result, threshold: Severity) -> bool:
    return any(severity_rank(f.severity) >= severity_rank(threshold) for f in result.findings)


if __name__ == "__main__":
    app()
