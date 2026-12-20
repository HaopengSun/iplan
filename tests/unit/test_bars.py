from __future__ import annotations

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from conftest import et, make_daily
from iplan.core.bars import add_mas, to_monthly, to_weekly


def _days(*dates: str) -> pd.DataFrame:
    idx = pd.DatetimeIndex(list(dates), name="date")
    n = len(idx)
    return pd.DataFrame(
        {
            "open": [10.0 + i for i in range(n)],
            "high": [20.0 + i for i in range(n)],
            "low": [5.0 + i for i in range(n)],
            "close": [11.0 + i for i in range(n)],
            "volume": [100.0] * n,
        },
        index=idx,
    )


def test_weekly_ohlcv_aggregation():
    daily = _days("2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11")
    w = to_weekly(daily, now=et(2026, 12, 14))
    assert len(w) == 1
    row = w.iloc[0]
    assert w.index[0] == pd.Timestamp("2026-12-11")
    assert (row.open, row.high, row.low, row.close, row.volume) == (10, 24, 5, 15, 500)


def test_holiday_week_is_labelled_by_its_last_trading_day():
    # Good Friday 2026-04-03: the week ends Thursday.
    daily = _days("2026-03-30", "2026-03-31", "2026-04-01", "2026-04-02")
    w = to_weekly(daily, now=et(2026, 4, 6))
    assert w.index[0] == pd.Timestamp("2026-04-02")


def test_unfinished_week_is_dropped():
    daily = _days("2026-12-11", "2026-12-14", "2026-12-15")  # Fri, then Mon-Tue of next week
    assert to_weekly(daily, now=et(2026, 12, 15)).index.tolist() == [pd.Timestamp("2026-12-11")]


def test_friday_week_counts_only_after_the_close():
    daily = _days("2026-12-14", "2026-12-18")
    assert len(to_weekly(daily, now=et(2026, 12, 18, 15))) == 0
    assert len(to_weekly(daily, now=et(2026, 12, 18, 17))) == 1


def test_moving_averages_need_a_full_window():
    daily = make_daily(start="2026-01-05", end="2026-12-18")
    w = add_mas(to_weekly(daily, now=et(2026, 12, 19)))
    assert w["ma20"].iloc[:19].isna().all()
    assert w["ma20"].iloc[19] == pytest.approx(w["close"].iloc[:20].mean())
    assert w["ma5"].iloc[-1] == pytest.approx(w["close"].iloc[-5:].mean())


def test_monthly_bars():
    daily = make_daily(start="2026-01-02", end="2026-03-31")
    m = to_monthly(daily)
    assert m.index.tolist() == [
        pd.Timestamp("2026-01-30"),
        pd.Timestamp("2026-02-27"),
        pd.Timestamp("2026-03-31"),
    ]


@given(st.integers(min_value=0, max_value=400))
def test_weekly_volume_is_conserved(cut):
    daily = make_daily(start="2025-01-01", end="2026-12-18").iloc[: cut + 1]
    w = to_weekly(daily, now=et(2027, 1, 4))
    assert w["volume"].sum() == pytest.approx(daily["volume"].sum())
    assert w["high"].max() == pytest.approx(daily["high"].max())
