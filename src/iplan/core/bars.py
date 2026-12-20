"""Resample daily bars to weekly (W-FRI) and monthly bars.

A weekly bar is labelled by its last trading day, so a holiday week that ends
on Thursday is labelled Thursday. The current, unfinished week is dropped, so a
run in the middle of the week uses last Friday's close.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from iplan.core import clock

_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
MA_WINDOWS = (5, 10, 20)


def _resample(daily: pd.DataFrame, freq: str) -> tuple[pd.DataFrame, pd.PeriodIndex]:
    if daily.empty:
        out = pd.DataFrame(columns=list(_AGG), dtype="float64")
        out.index = pd.DatetimeIndex([], name="date")
        return out, pd.PeriodIndex([], freq=freq)
    periods = daily.index.to_period(freq)
    grouped = daily[list(_AGG)].groupby(periods)
    out = grouped.agg(_AGG)
    out.index = pd.DatetimeIndex(daily.index.to_series().groupby(periods).max().values, name="date")
    return out, grouped.size().index


def to_weekly(
    daily: pd.DataFrame, now: datetime | None = None, drop_incomplete: bool = True
) -> pd.DataFrame:
    """Weekly OHLCV bars ending Friday, labelled by each week's last trading day."""
    weekly, periods = _resample(daily, "W-FRI")
    if drop_incomplete and len(weekly):
        now = now or clock.now_et()
        friday = periods[-1].end_time.date()
        closed = now.time() >= clock.MARKET_CLOSE
        complete = friday < now.date() or (friday == now.date() and closed)
        if not complete:
            weekly = weekly.iloc[:-1]
    return weekly


def to_monthly(daily: pd.DataFrame) -> pd.DataFrame:
    """Monthly OHLCV bars (report charts only), labelled by each month's last trading day."""
    monthly, _ = _resample(daily, "M")
    return monthly


def add_mas(weekly: pd.DataFrame, windows: tuple[int, ...] = MA_WINDOWS) -> pd.DataFrame:
    """Add simple moving averages of the weekly close (ma5, ma10, ma20).

    An MA is NaN until it has a full window, so the trend rule can skip those weeks.
    """
    out = weekly.copy()
    for w in windows:
        out[f"ma{w}"] = out["close"].rolling(w, min_periods=w).mean()
    return out
