"""Command-line entry point.

`agent-boundary-scan scan <path>` runs the full pipeline (DESIGN.md §4) and renders findings as a
console table, JSON, or SARIF. Exit codes: 0 = clean (no finding at/above the fail threshold),
1 = a finding at/above the threshold was found (CI gate trips), 2 = usage/scan error.
"""

from __future__ import annotations

from pathlib import Path

import typer

from agent_boundary_scan import __version__
from agent_boundary_scan.config import Config, load_config, load_config_file
from agent_boundary_scan.ir import Confidence, Severity
from agent_boundary_scan.pipeline import scan_path
from agent_boundary_scan.reporting import FORMATS
from agent_boundary_scan.rules.scoring import confidence_rank, severity_rank

app = typer.Typer(
    name="agent-boundary-scan",
    help="Detect confused-deputy vulnerabilities in agent graphs (MCP, LangGraph, OpenAI Agents, "
    "CrewAI, Pydantic AI, AutoGen, Google ADK).",
    no_args_is_help=True,
)


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f"agent-boundary-scan {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_print_version,
        is_eager=True,
        help="Show the version and exit.",
    ),
) -> None:
    """agent-boundary-scan: static analysis for confused-deputy paths in agent graphs."""


@app.command()
def scan(
    path: str = typer.Argument(..., help="A .py, .json or TS/JS file, or a directory."),
    output_format: str = typer.Option(
        "console", "--format", "-f", help="console | json | sarif"
    ),
    output: str | None = typer.Option(
        None, "--output", "-o", help="Write the report to a file instead of stdout."
    ),
    fail_on: str | None = typer.Option(
        None, "--fail-on", help="Severity gate: CRITICAL | HIGH | MEDIUM | LOW (default: config)."
    ),
    min_confidence: str | None = typer.Option(
        None,
        "--min-confidence",
        help="Only findings at or above this confidence trip the exit code: "
        "HIGH | MEDIUM | LOW (default: config, LOW). All findings are still reported.",
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Also exit 1 when the scan has gaps: nothing was scanned, constructs were left "
        "unresolved, or path enumeration was truncated.",
    ),
    config_path: str | None = typer.Option(
        None, "--config", help="Path to an .agent-boundary-scan.yml (default: next to target)."
    ),
    include_tests: bool = typer.Option(
        False, "--include-tests", help="Also scan test code (skipped by default in directories)."
    ),
) -> None:
    """Scan a path for unmitigated source->sink paths and other agent-boundary findings."""
    if output_format not in FORMATS:
        formats = ", ".join(FORMATS)
        typer.echo(f"error: unknown format '{output_format}' (expected: {formats})", err=True)
        raise typer.Exit(code=2)

    try:
        config = _resolve_config(path, config_path, fail_on, include_tests, min_confidence, strict)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    for key in config.unknown_keys:
        typer.echo(f"warning: ignoring unknown config key {key}", err=True)

    threshold = _parse_severity(config.fail_on_severity)
    if threshold is None:
        typer.echo(f"error: invalid fail-on severity '{config.fail_on_severity}'", err=True)
        raise typer.Exit(code=2)

    min_conf = _parse_confidence(config.min_confidence)
    if min_conf is None:
        typer.echo(f"error: invalid min-confidence '{config.min_confidence}'", err=True)
        raise typer.Exit(code=2)

    try:
        result = scan_path(path, config)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    if not result.files_scanned:
        # Matters most for json/sarif, where "no findings" is indistinguishable from clean.
        typer.echo(f"warning: no scannable files (.py, .json, TS/JS) found in {path}", err=True)

    rendered = FORMATS[output_format](result)
    if output:
        Path(output).write_text(rendered + "\n", encoding="utf-8")
        typer.echo(f"wrote {output_format} report to {output}", err=True)
    else:
        typer.echo(rendered)

    tripped = _gate_tripped(result, threshold, min_conf)
    if config.strict:
        gaps = _scan_gaps(result)
        for gap in gaps:
            typer.echo(f"strict: {gap}", err=True)
        tripped = tripped or bool(gaps)
    if tripped:
        raise typer.Exit(code=1)
    raise typer.Exit(code=0)


def _resolve_config(
    path: str,
    config_path: str | None,
    fail_on: str | None,
    include_tests: bool = False,
    min_confidence: str | None = None,
    strict: bool = False,
) -> Config:
    config = load_config_file(config_path) if config_path else load_config(path)
    if fail_on:
        config.fail_on_severity = fail_on.upper()
    if min_confidence:
        config.min_confidence = min_confidence.upper()
    if include_tests:
        config.include_tests = True
    if strict:
        config.strict = True
    return config


def _parse_severity(value: str) -> Severity | None:
    try:
        return Severity(value.upper())
    except ValueError:
        return None


def _scan_gaps(result) -> list[str]:
    """Reasons a clean result may not be trustworthy (what `--strict` turns into a failure)."""
    gaps = []
    if not result.files_scanned:
        gaps.append("no files were scanned")
    if result.unresolved:
        gaps.append(f"{len(result.unresolved)} construct(s) could not be analyzed")
    if result.truncated:
        gaps.append("path enumeration was truncated")
    return gaps


def _parse_confidence(value: str) -> Confidence | None:
    try:
        return Confidence(value.upper())
    except ValueError:
        return None


def _gate_tripped(result, threshold: Severity, min_conf: Confidence = Confidence.LOW) -> bool:
    """True if any finding has a (severity, confidence) pair meeting both thresholds.

    A finding about one sink can hold several pairs, one per capability (e.g. a CRITICAL capability
    known only by keyword and a HIGH one known from call evidence); any pair can trip the gate.
    """

    def meets(severity: Severity, confidence: Confidence) -> bool:
        severe = severity_rank(severity) >= severity_rank(threshold)
        return severe and confidence_rank(confidence) >= confidence_rank(min_conf)

    for f in result.findings:
        pairs = [(f.severity, f.confidence)]
        pairs += [(s.severity, s.confidence) for s in f.capability_scores]
        if any(meets(sev, conf) for sev, conf in pairs):
            return True
    return False


if __name__ == "__main__":
    app()
