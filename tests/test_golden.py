"""Golden snapshot of every fixture's scan output (roadmap gate 5).

Any change to findings, messages, remediation, classification evidence or unresolved constructs on
an existing fixture fails this test, so a phase can never silently change what the tool already
reports. When a change is intended, regenerate and review the diff of `tests/golden/fixtures.json`:

    UPDATE_GOLDEN=1 pytest tests/test_golden.py

Paths are stored relative to `fixtures/` with forward slashes so the snapshot is OS-independent.
"""

import json
import os
from pathlib import Path

import pytest

from agent_boundary_scan.extraction import typescript
from agent_boundary_scan.pipeline import scan_path

pytestmark = pytest.mark.skipif(not typescript.available(), reason="needs the ts extra")

_ROOT = Path(__file__).resolve().parent.parent / "fixtures"
_GOLDEN = Path(__file__).resolve().parent / "golden" / "fixtures.json"


def _rel(path: str | None) -> str | None:
    if path is None:
        return None
    return Path(path).resolve().relative_to(_ROOT).as_posix()


def _snapshot() -> dict:
    out: dict = {}
    for fixture in sorted(
        p for p in _ROOT.rglob("*")
        if p.suffix in {".py", ".json", ".ts"} and not p.name.startswith(("tsconfig", "jsconfig"))
    ):
        result = scan_path(fixture)
        findings = []
        for f in result.findings:
            d = f.model_dump(mode="json")
            d["file"] = _rel(d["file"])
            findings.append(d)
        unresolved = []
        for u in result.unresolved:
            d = u.model_dump(mode="json")
            d["file"] = _rel(d["file"])
            unresolved.append(d)
        out[fixture.relative_to(_ROOT).as_posix()] = {
            "findings": findings,
            "unresolved": unresolved,
            "notes": result.notes,
            "truncated": result.truncated,
        }
    return out


def test_fixture_output_matches_golden_snapshot():
    current = _snapshot()
    if os.environ.get("UPDATE_GOLDEN") == "1":
        _GOLDEN.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    expected = json.loads(_GOLDEN.read_text(encoding="utf-8"))
    assert sorted(current) == sorted(expected), "fixture set changed; regenerate the snapshot"
    for name in sorted(expected):
        assert current[name] == expected[name], f"{name}: output changed (see module docstring)"
