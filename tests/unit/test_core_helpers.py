from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from conftest import make_daily
from iplan.core import events, universe
from iplan.core.data.shares import shares_daily, split_adjust_shares
from iplan.core.data.yfinance import normalize_history


def test_split_adjust_compounds_splits():
    shares = pd.DataFrame(
        {"shares": [100.0, 100.0, 100.0], "source": "history"},
        index=pd.DatetimeIndex(["2019-01-02", "2022-01-03", "2025-01-02"]),
    )
    splits = pd.Series([2.0, 2.0], index=pd.DatetimeIndex(["2020-06-01", "2024-06-01"]))
    assert split_adjust_shares(shares, splits)["shares"].tolist() == [400.0, 200.0, 100.0]


def test_shares_daily_forward_fills_and_flags_backfill():
    shares = pd.DataFrame(
        {"shares": [10.0, 20.0], "source": "history"},
        index=pd.DatetimeIndex(["2026-01-07", "2026-01-09"]),
    )
    idx = pd.bdate_range("2026-01-05", "2026-01-12")
    out = shares_daily(shares, idx)
    assert out["shares"].tolist() == [10, 10, 10, 10, 20, 20]
    assert out["backfilled"].tolist() == [True, True, False, False, False, False]


def test_three_year_rule():
    today = date(2026, 12, 18)
    young = make_daily(start="2025-06-02", end="2026-12-18")
    old = make_daily(start="2015-01-02", end="2026-12-18")
    assert "only 1.5 years" in universe.history_problem(young, today, 3)
    assert universe.history_problem(old, today, 3) is None


def test_backtest_start_moves_forward_when_warmup_does_not_fit():
    prices = make_daily(start="2016-03-01", end="2026-12-18")
    start, warning = universe.backtest_start(prices, date(2011, 1, 1), warmup_years=3)
    assert start == date(2019, 3, 1)
    assert "moved" in warning
    assert universe.backtest_start(prices, date(2020, 1, 1), 3) == (date(2020, 1, 1), None)


def test_earnings_helpers():
    dates = pd.DatetimeIndex(["2026-08-27", "2026-11-19", "2027-02-25"])
    assert events.next_earnings(dates, date(2026, 12, 18)) == date(2027, 2, 25)
    assert events.earnings_between(dates, date(2026, 11, 1), date(2026, 11, 30))
    assert not events.earnings_between(dates, date(2026, 12, 1), date(2027, 1, 31))
    assert events.next_earnings(None, date(2026, 1, 1)) is None


def test_normalize_yfinance_history():
    idx = pd.DatetimeIndex(
        ["2026-12-17 00:00", "2026-12-18 00:00", "2026-12-18 00:00"], tz="America/New_York"
    )
    raw = pd.DataFrame(
        {
            "Open": [1.0, 2.0, 2.5],
            "High": [1.0, 2.0, 2.5],
            "Low": [1.0, 2.0, 2.5],
            "Close": [1.0, 2.0, 2.5],
            "Adj Close": [0.9, 1.9, 2.4],
            "Volume": [10, 20, 25],
            "Dividends": [0.0, 0.0, 0.0],
            "Stock Splits": [0.0, 10.0, 10.0],
        },
        index=idx,
    )
    df = normalize_history(raw)
    assert df.index.tz is None
    assert list(df.columns) == ["open", "high", "low", "close", "volume", "split"]
    assert df.loc["2026-12-18", "close"] == pytest.approx(2.5), "duplicates keep the last row"
    assert df["split"].tolist() == [0.0, 10.0]
