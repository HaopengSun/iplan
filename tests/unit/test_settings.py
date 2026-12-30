from __future__ import annotations

from pathlib import Path

import pytest

from iplan.core.errors import ConfigError
from iplan.settings import load_settings, load_strategy_config
from iplan.strategies import get

REPO_CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def test_defaults_without_config_files(isolated_home):
    s = load_settings()
    assert s.config_dir is None
    assert s.cache_dir == isolated_home / "cache"
    assert s.watchlist_tickers()[0] == "NVDA"
    assert s.index_for("nvda") == "SOXX"
    assert s.index_for("TSLA") == "QQQ"
    assert s.index_tickers() == ["SOXX", "QQQ"]


def test_repo_default_yaml_loads_and_follows_iplan_home(isolated_home):
    s = load_settings(REPO_CONFIGS)
    assert s.data.min_history_years == 3
    assert len(s.watchlist) == 7
    # ~/.iplan paths in the YAML move with IPLAN_HOME, so tests never touch the real cache.
    assert s.cache_dir == isolated_home / "cache"
    assert s.store_path == isolated_home / "results.duckdb"


def test_overrides_win(tmp_path):
    s = load_settings(overrides={"data": {"warmup_years": 5}})
    assert s.data.warmup_years == 5
    assert s.data.default_years == 15


def test_unknown_keys_are_errors(tmp_path):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "default.yaml").write_text("data:\n  min_histroy_years: 2\n")
    with pytest.raises(ConfigError, match="min_histroy_years"):
        load_settings(cfg)


def test_bad_yaml_and_missing_folder(tmp_path):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "default.yaml").write_text("data: [unclosed\n")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_settings(cfg)
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "nope")


def test_config_dir_from_env(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "default.yaml").write_text("default_index: SPY\n")
    monkeypatch.setenv("IPLAN_CONFIG_DIR", str(cfg))
    assert load_settings().default_index == "SPY"


def test_strategy_yaml_matches_the_defaults_in_code():
    params = get("chip_support").Params
    values = load_strategy_config(REPO_CONFIGS, "chip_support")
    assert params(**values) == params()
    assert load_strategy_config(REPO_CONFIGS, "nope") == {}
