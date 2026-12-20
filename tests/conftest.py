"""Shared fixtures: a fake DataSource with synthetic prices and a fixed clock."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from iplan.core.clock import ET
from iplan.core.data.source import PRICE_COLUMNS, empty_shares


def make_daily(
    start: str = "2008-01-02",
    end: str = "2026-12-18",
    price: float = 100.0,
    splits: dict[str, float] | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Business-day OHLCV with a gentle random walk. `splits` marks split days (date -> ratio)."""
    idx = pd.bdate_range(start, end, name="date")
    rng = np.random.default_rng(seed)
    close = price * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(idx))))
    df = pd.DataFrame(
        {
            "open": close * 0.995,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1_000_000, 5_000_000, len(idx)).astype("float64"),
            "split": 0.0,
        },
        index=idx,
    )
    for d, ratio in (splits or {}).items():
        df.loc[pd.Timestamp(d), "split"] = ratio
    return df


def et(y: int, m: int, d: int, hh: int = 18, mm: int = 0) -> datetime:
    return datetime(y, m, d, hh, mm, tzinfo=ET)


class FakeSource:
    """Serves slices of a fixed frame and records every call."""

    name = "fake"

    def __init__(
        self,
        daily: pd.DataFrame | None = None,
        shares: pd.DataFrame | None = None,
        splits: pd.Series | None = None,
        earnings: list[str] | None = None,
    ) -> None:
        self.frame = daily if daily is not None else make_daily()
        self.shares_frame = shares
        self.splits_series = splits
        self.earnings_dates = earnings or []
        self.calls: list[tuple[str, str, date | None]] = []

    def daily(self, ticker: str, start: date, end: date | None = None) -> pd.DataFrame:
        self.calls.append(("daily", ticker, start))
        df = self.frame[self.frame.index >= pd.Timestamp(start)]
        if end:
            df = df[df.index <= pd.Timestamp(end)]
        return df.copy()

    def splits(self, ticker: str) -> pd.Series:
        self.calls.append(("splits", ticker, None))
        if self.splits_series is not None:
            return self.splits_series
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], name="date"))

    def shares(self, ticker: str, start: date) -> pd.DataFrame:
        self.calls.append(("shares", ticker, start))
        return self.shares_frame if self.shares_frame is not None else empty_shares()

    def earnings(self, ticker: str) -> pd.DatetimeIndex:
        self.calls.append(("earnings", ticker, None))
        return pd.DatetimeIndex(pd.to_datetime(self.earnings_dates), name="date")

    def daily_calls(self) -> list[tuple[str, str, date | None]]:
        return [c for c in self.calls if c[0] == "daily"]


class Clock:
    """A settable 'now' for MarketData."""

    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def cache_dir(tmp_path: Path) -> Path:
    return tmp_path / "cache"


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Never touch the real ~/.iplan or ./configs during tests."""
    home = tmp_path / "home"
    monkeypatch.setenv("IPLAN_HOME", str(home))
    monkeypatch.delenv("IPLAN_CONFIG_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    return home


__all__ = ["PRICE_COLUMNS", "Clock", "FakeSource", "et", "make_daily"]
