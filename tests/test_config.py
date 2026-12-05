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


def test_unknown_keys_are_ignored_but_recorded(tmp_path):
    p = _write(tmp_path, "trusted_boundaries: [a]\nfuture_option: 42\n")
    cfg = load_config_file(p)
    assert cfg.trusted_boundaries == ["a"]
    assert cfg.unknown_keys == ["'future_option'"]


def test_typo_suggests_the_intended_key(tmp_path):
    p = _write(tmp_path, "trusted_boundary: [a]\nfail_on: HIGH\n")
    cfg = load_config_file(p)
    assert cfg.trusted_boundaries == []  # the typo'd setting is not applied...
    assert any("did you mean 'trusted_boundaries'" in k for k in cfg.unknown_keys)  # ...but loud


def test_unknown_keys_are_not_serialized(tmp_path):
    cfg = load_config_file(_write(tmp_path, "oops: 1\n"))
    assert "unknown_keys" not in cfg.model_dump()


def test_missing_config_file_raises_value_error(tmp_path):
    with pytest.raises(ValueError, match="cannot read config file"):
        load_config_file(tmp_path / "nope.yml")


def test_directory_as_config_file_raises_value_error(tmp_path):
    with pytest.raises(ValueError, match="cannot read config file"):
        load_config_file(tmp_path)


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
