"""Unit tests for config loading."""

import pytest

from agent_boundary_scan.config import Config, load_config, load_config_file


def _write(tmp_path, text, name=".agent-boundary-scan.yml"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_defaults_when_no_file(tmp_path):
    cfg = load_config(tmp_path)
    assert cfg.trusted_boundaries == []
    assert cfg.fail_on_severity == "HIGH"


def test_loads_trusted_boundaries(tmp_path):
    _write(
        tmp_path,
        "trusted_boundaries:\n  - approval_node\n  - my.validate\nfail_on_severity: CRITICAL\n",
    )
    cfg = load_config(tmp_path)
    assert cfg.trusted_boundaries == ["approval_node", "my.validate"]
    assert cfg.fail_on_severity == "CRITICAL"


def test_unknown_keys_are_ignored(tmp_path):
    p = _write(tmp_path, "trusted_boundaries: [a]\nfuture_option: 42\n")
    cfg = load_config_file(p)
    assert cfg.trusted_boundaries == ["a"]


def test_empty_file_is_defaults(tmp_path):
    p = _write(tmp_path, "")
    assert load_config_file(p) == Config()


def test_invalid_yaml_raises(tmp_path):
    p = _write(tmp_path, "trusted_boundaries: [unclosed\n")
    with pytest.raises(ValueError, match="invalid YAML"):
        load_config_file(p)


def test_non_mapping_root_raises(tmp_path):
    p = _write(tmp_path, "- just\n- a\n- list\n")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_config_file(p)


def test_load_config_from_file_target_uses_its_directory(tmp_path):
    _write(tmp_path, "trusted_boundaries: [x]\n")
    target_file = tmp_path / "graph.py"
    target_file.write_text("# code\n", encoding="utf-8")
    cfg = load_config(target_file)
    assert cfg.trusted_boundaries == ["x"]
