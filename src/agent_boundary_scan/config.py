"""Configuration loading for `.agent-boundary-scan.yml`.

The config is the one place the tool takes the user's word for it (DESIGN.md §3): a checked-in,
diffable file that names nodes to trust as boundaries and sets the CI severity threshold. Keeping
it a file (not an in-code decorator) makes it work for MCP-manifest-only scans too, and keeps every
trust override auditable in one PR-visible place.
"""

from __future__ import annotations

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
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{p}: invalid YAML: {exc}") from exc
    if data is None:
        return Config()
    if not isinstance(data, dict):
        raise ValueError(f"{p}: config root must be a mapping")
    return Config(**data)
