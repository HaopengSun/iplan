"""Earnings-date helpers.

Yahoo's earnings history can have gaps in older years; `coverage_start` tells
reports how far back the dates reach.
"""

from __future__ import annotations

from datetime import date

import pandas as pd


def next_earnings(dates: pd.DatetimeIndex | None, asof: date) -> date | None:
    """First earnings date strictly after `asof`, or None if unknown."""
    if dates is None or len(dates) == 0:
        return None
    future = dates[dates > pd.Timestamp(asof)]
    return future.min().date() if len(future) else None


def earnings_between(dates: pd.DatetimeIndex | None, start: date, end: date) -> bool:
    """True if any earnings date falls in [start, end]."""
    if dates is None or len(dates) == 0:
        return False
    return bool(((dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))).any())


def coverage_start(dates: pd.DatetimeIndex | None) -> date | None:
    if dates is None or len(dates) == 0:
        return None
    return dates.min().date()
