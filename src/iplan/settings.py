"""Settings: built-in defaults <- configs/default.yaml <- CLI overrides.

One Settings object is built at startup and passed down; nothing deeper reads
files or environment variables.

Environment variables:
    IPLAN_HOME        where cache, results and logs live (default ~/.iplan)
    IPLAN_CONFIG_DIR  folder holding default.yaml (default ./configs if present)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from iplan.core.errors import ConfigError


class _Strict(BaseModel):
    # Unknown keys are an error, so a typo in a YAML file never goes unnoticed.
    model_config = ConfigDict(extra="forbid")


def _expand(p: Path | str | None) -> Path | None:
    return None if p is None else Path(os.path.expanduser(str(p)))


class DataSettings(_Strict):
    source: Literal["yfinance"] = "yfinance"
    cache_dir: Path | None = None
    min_history_years: float = Field(3.0, ge=0)
    warmup_years: int = Field(3, ge=0)
    default_years: int = Field(15, ge=1)
    requests_per_second: float = Field(2.0, gt=0)
    retries: int = Field(3, ge=1)

    @field_validator("cache_dir", mode="before")
    @classmethod
    def _expand_cache(cls, v: Any) -> Path | None:
        return _expand(v)


class StoreSettings(_Strict):
    path: Path | None = None

    @field_validator("path", mode="before")
    @classmethod
    def _expand_path(cls, v: Any) -> Path | None:
        return _expand(v)


class ReportSettings(_Strict):
    out_dir: Path = Path("reports")
    plotly_js: Literal["cdn", "inline"] = "cdn"


class WebSettings(_Strict):
    host: str = "127.0.0.1"
    port: int = 8050
    max_jobs: int = Field(1, ge=1)


class WatchItem(_Strict):
    ticker: str
    index: str | None = None

    @field_validator("ticker", "index")
    @classmethod
    def _upper(cls, v: str | None) -> str | None:
        return v.strip().upper() if v else v


DEFAULT_WATCHLIST = [
    WatchItem(ticker="NVDA", index="SOXX"),
    WatchItem(ticker="AMD", index="SOXX"),
    WatchItem(ticker="INTC", index="SOXX"),
    WatchItem(ticker="GOOGL", index="QQQ"),
    WatchItem(ticker="AMZN", index="QQQ"),
    WatchItem(ticker="META", index="QQQ"),
    WatchItem(ticker="MSFT", index="QQQ"),
]


class Settings(_Strict):
    home: Path
    config_dir: Path | None = None
    data: DataSettings = DataSettings()
    store: StoreSettings = StoreSettings()
    reports: ReportSettings = ReportSettings()
    web: WebSettings = WebSettings()
    watchlist: list[WatchItem] = Field(default_factory=lambda: list(DEFAULT_WATCHLIST))
    default_index: str = "QQQ"

    @property
    def cache_dir(self) -> Path:
        return self.data.cache_dir or self.home / "cache"

    @property
    def store_path(self) -> Path:
        return self.store.path or self.home / "results.duckdb"

    @property
    def logs_dir(self) -> Path:
        return self.home / "logs"

    def watchlist_tickers(self) -> list[str]:
        return [w.ticker for w in self.watchlist]

    def index_for(self, ticker: str) -> str:
        t = ticker.upper()
        for w in self.watchlist:
            if w.ticker == t and w.index:
                return w.index
        return self.default_index

    def index_tickers(self) -> list[str]:
        """Sector indexes the watchlist relies on, in first-seen order."""
        seen: dict[str, None] = {}
        for w in self.watchlist:
            seen.setdefault(w.index or self.default_index, None)
        return list(seen)


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def resolve_config_dir(config_dir: Path | None = None) -> Path | None:
    if config_dir is not None:
        return _expand(config_dir)
    env = os.environ.get("IPLAN_CONFIG_DIR")
    if env:
        return _expand(env)
    local = Path.cwd() / "configs"
    return local if local.is_dir() else None


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} is not valid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must be a mapping of settings")
    return raw


def load_strategy_config(config_dir: Path | None, name: str) -> dict[str, Any]:
    """A strategy's own settings from configs/strategies/<name>.yaml; {} without a file."""
    return {} if config_dir is None else _read_yaml(config_dir / "strategies" / f"{name}.yaml")


def load_settings(
    config_dir: Path | None = None, overrides: dict[str, Any] | None = None
) -> Settings:
    cfg_dir = resolve_config_dir(config_dir)
    raw: dict[str, Any] = {}
    if cfg_dir is not None:
        if not cfg_dir.is_dir():
            raise ConfigError(f"Config folder not found: {cfg_dir}")
        raw = _read_yaml(cfg_dir / "default.yaml")

    home = _expand(os.environ.get("IPLAN_HOME") or "~/.iplan")
    raw = _deep_merge({"home": home, "config_dir": cfg_dir}, raw)
    if overrides:
        raw = _deep_merge(raw, overrides)
    # An IPLAN_HOME set in the environment also moves paths left at their ~/.iplan defaults.
    if os.environ.get("IPLAN_HOME"):
        raw = _rehome(raw, home)

    try:
        return Settings.model_validate(raw)
    except ValidationError as e:
        lines = [f"  {'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()]
        raise ConfigError("Invalid settings:\n" + "\n".join(lines)) from e


def _rehome(raw: dict[str, Any], home: Path | None) -> dict[str, Any]:
    default_home = _expand("~/.iplan")
    for section, key in (("data", "cache_dir"), ("store", "path")):
        val = raw.get(section, {}).get(key)
        if val is not None and home is not None:
            p = _expand(val)
            if p is not None and default_home is not None and p.is_relative_to(default_home):
                raw[section] = {**raw[section], key: home / p.relative_to(default_home)}
    return raw
