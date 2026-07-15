import dataclasses
from pathlib import Path

import pytest

from app.intel.core.config import (
    DEFAULT_TEMPLATE,
    IntelConfig,
    load_config,
    write_default_template,
)
from app.intel.core.errors import ConfigError


def test_defaults_when_file_missing(tmp_path):
    cfg = load_config(path=tmp_path / "absent.toml")
    assert cfg == IntelConfig()
    assert cfg.data.shard_count == 32
    assert cfg.scoring.weights()["technical"] == 20.0


def test_toml_overlay_merges(tmp_path):
    path = tmp_path / "intel.toml"
    path.write_text('[data]\nshard_count = 8\n\n[decision]\nenter_score = 90.0\n')
    cfg = load_config(path=path)
    assert cfg.data.shard_count == 8
    assert cfg.decision.enter_score == 90.0
    # untouched sections keep defaults
    assert cfg.data.bars_fresh_seconds == 900.0
    assert cfg.runtime.parallel is True


def test_overrides_beat_file(tmp_path):
    path = tmp_path / "intel.toml"
    path.write_text("[data]\nshard_count = 8\n")
    cfg = load_config(path=path, overrides={"data": {"shard_count": 4}})
    assert cfg.data.shard_count == 4


def test_all_violations_reported_at_once(tmp_path):
    path = tmp_path / "intel.toml"
    path.write_text(
        "[data]\nshard_count = 0\n\n"
        "[decision]\nenter_score = 50.0\nexit_score = 60.0\n\n"
        "[scoring]\nwinsor_quantile = 0.5\n"
    )
    with pytest.raises(ConfigError) as excinfo:
        load_config(path=path)
    err = excinfo.value
    assert len(err.violations) >= 3
    text = str(err)
    assert "shard_count" in text
    assert "exit_score < enter_score" in text
    assert "winsor_quantile" in text


def test_unknown_keys_and_sections_rejected(tmp_path):
    path = tmp_path / "intel.toml"
    path.write_text("[data]\nshardcount = 8\n\n[nonsense]\nx = 1\n")
    with pytest.raises(ConfigError) as excinfo:
        load_config(path=path)
    text = str(excinfo.value)
    assert "unknown key data.shardcount" in text
    assert "unknown section [nonsense]" in text


def test_type_mismatch_rejected(tmp_path):
    path = tmp_path / "intel.toml"
    path.write_text('[data]\nshard_count = "many"\n')
    with pytest.raises(ConfigError) as excinfo:
        load_config(path=path)
    assert "expected int" in str(excinfo.value)


def test_config_is_frozen():
    cfg = IntelConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.data = None  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.data.shard_count = 1  # type: ignore[misc]


def test_pillar_weight_validation():
    with pytest.raises(ConfigError) as excinfo:
        load_config(overrides={"scoring": {"pillar_weights": {"technical": -1.0, "astrology": 5.0}}})
    text = str(excinfo.value)
    assert "unknown pillar 'astrology'" in text
    assert "must be >= 0" in text


def test_default_template_matches_defaults(tmp_path):
    """Drift guard: the commented first-run template must load to exactly the
    built-in defaults, or new-user config would silently diverge from code."""
    path = tmp_path / "intel.toml"
    path.write_text(DEFAULT_TEMPLATE)
    assert load_config(path=path) == IntelConfig()


def test_write_default_template_never_clobbers(tmp_path):
    path = tmp_path / "intel.toml"
    write_default_template(path)
    assert path.read_text() == DEFAULT_TEMPLATE
    path.write_text("[data]\nshard_count = 2\n")
    write_default_template(path)  # must refuse to overwrite user edits
    assert "shard_count = 2" in path.read_text()


def test_runtime_worker_resolution():
    cfg = load_config(overrides={"runtime": {"max_workers": 3}})
    assert cfg.runtime.resolved_workers() == 3
    auto = IntelConfig().runtime.resolved_workers()
    assert auto >= 1
