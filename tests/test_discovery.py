"""File discovery for directory scans: test-code skipping and ancestor-directory independence."""

from pathlib import Path

from typer.testing import CliRunner

from agent_boundary_scan.cli import app
from agent_boundary_scan.config import Config
from agent_boundary_scan.pipeline import scan_path

runner = CliRunner()


def _tree(root, vulnerable_langgraph):
    for rel in (
        "app/graph.py",
        "tests/test_graph.py",
        "app/tests/helper.py",
        "app/test_inline.py",
        "app/inline_test.py",
        "app/conftest.py",
    ):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(vulnerable_langgraph, encoding="utf-8")
    return root


def _names(result):
    return sorted(Path(f).name for f in result.files_scanned)  # native separators on Windows


def test_directory_scan_skips_test_code_by_default_and_says_so(tmp_path, vulnerable_langgraph):
    result = scan_path(_tree(tmp_path, vulnerable_langgraph))
    assert _names(result) == ["graph.py"]
    assert any("skipped 5 test file(s)" in n for n in result.notes)  # never silent


def test_include_tests_scans_everything(tmp_path, vulnerable_langgraph):
    result = scan_path(_tree(tmp_path, vulnerable_langgraph), Config(include_tests=True))
    assert len(result.files_scanned) == 6
    assert not any("test file(s)" in n for n in result.notes)


def test_explicitly_named_test_file_is_always_scanned(tmp_path, vulnerable_langgraph):
    _tree(tmp_path, vulnerable_langgraph)
    result = scan_path(tmp_path / "tests" / "test_graph.py")
    assert result.findings


def test_scanning_a_tests_directory_itself_works(tmp_path, vulnerable_langgraph):
    """Test-ness is judged relative to the scan root, so `scan tests/` is not emptied."""
    _tree(tmp_path, vulnerable_langgraph)
    result = scan_path(tmp_path / "app" / "tests")
    assert _names(result) == ["helper.py"]


def test_ancestor_directory_names_never_cause_files_to_be_skipped(tmp_path, vulnerable_langgraph):
    """Regression: a checkout under .../env/, .../build/, .../venv/ used to scan zero files."""
    for ancestor in ("env", "build", "dist", "venv", "node_modules", "tests"):
        root = tmp_path / ancestor / "proj"
        root.mkdir(parents=True)
        (root / "graph.py").write_text(vulnerable_langgraph, encoding="utf-8")
        result = scan_path(root)
        assert result.files_scanned, f"project under '{ancestor}/' scanned nothing"
        assert result.findings, ancestor


def test_vendored_dirs_inside_the_root_are_still_skipped(tmp_path, vulnerable_langgraph):
    (tmp_path / "venv" / "lib").mkdir(parents=True)
    (tmp_path / "venv" / "lib" / "dep.py").write_text(vulnerable_langgraph, encoding="utf-8")
    (tmp_path / "graph.py").write_text(vulnerable_langgraph, encoding="utf-8")
    assert _names(scan_path(tmp_path)) == ["graph.py"]


def test_cli_include_tests_flag(tmp_path, vulnerable_langgraph):
    _tree(tmp_path, vulnerable_langgraph)
    default = runner.invoke(app, ["scan", str(tmp_path), "-f", "json"])
    assert '"files_scanned": 1' in default.output
    flagged = runner.invoke(app, ["scan", str(tmp_path), "-f", "json", "--include-tests"])
    assert '"files_scanned": 6' in flagged.output
