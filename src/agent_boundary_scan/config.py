"""Configuration loading for `.agent-boundary-scan.yml`.

The config is the one place the tool takes the user's word for it (DESIGN.md §3): a checked-in,
diffable file that names nodes to trust as boundaries and sets the CI severity threshold. Keeping
it a file (not an in-code decorator) makes it work for MCP-manifest-only scans too, and keeps every
trust override auditable in one PR-visible place.
"""

from __future__ import annotations

import difflib
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

CONFIG_FILENAME = ".agent-boundary-scan.yml"


class Config(BaseModel):
    model_config = ConfigDict(extra="ignore")

    # Node ids/names to treat as trusted boundaries even if the static heuristics don't recognize
    # them. Every path cleared this way is labeled "boundary trusted via user override" in output.
    trusted_boundaries: list[str] = Field(default_factory=list)
    # Severity at or above which `scan` exits non-zero (CI gate); CLI `--fail-on` overrides it.
    fail_on_severity: str = "HIGH"
    # Findings whose confidence is below this are still reported but do not trip the exit code.
    # LOW (default) = every finding counts, so behavior is unchanged unless opted in.
    min_confidence: str = "LOW"
    # Also fail the gate when the scan has gaps (nothing scanned, unresolved constructs, truncated
    # path enumeration); CLI `--strict` sets it. Off by default: gaps warn but do not fail.
    strict: bool = False
    # Directory scans skip test code (tests/ dirs, test_*.py, *_test.py, conftest.py) by default.
    include_tests: bool = False
    # Keys present in the file that this version does not recognize (typically typos). Not part of
    # the file format; populated by `load_config_file` so the CLI can warn instead of silently
    # ignoring a setting the user believes is active.
    unknown_keys: list[str] = Field(default_factory=list, exclude=True)


def load_config(target: str | Path) -> Config:
    """Load config sitting next to a scan target (a directory, or a file's directory).

    Returns default Config if no file is present. Does not walk up the tree, so behavior is
    predictable and never picks up an unrelated config from an ancestor directory.
    """
    p = Path(target)
    base = p if p.is_dir() else p.parent
    candidate = base / CONFIG_FILENAME
    if candidate.is_file():
        return load_config_file(candidate)
    return Config()


def load_config_file(path: str | Path) -> Config:
    """Parse a specific config file. Raises ValueError on invalid YAML or a non-mapping root."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"{p}: cannot read config file: {exc.strerror or exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{p}: invalid YAML: {exc}") from exc
    if data is None:
        return Config()
    if not isinstance(data, dict):
        raise ValueError(f"{p}: config root must be a mapping")
    known = set(Config.model_fields) - {"unknown_keys"}
    unknown = sorted(str(key) for key in data if key not in known)
    config = Config(**{k: v for k, v in data.items() if k in known})
    config.unknown_keys = [_describe_unknown_key(key, known) for key in unknown]
    return config


def _describe_unknown_key(key: str, known: set[str]) -> str:
    close = difflib.get_close_matches(key, sorted(known), n=1)
    return f"'{key}' (did you mean '{close[0]}'?)" if close else f"'{key}'"
