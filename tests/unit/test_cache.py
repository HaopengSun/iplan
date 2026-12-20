from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from conftest import Clock, FakeSource, et, make_daily
from iplan.core.data.cache import MarketData
from iplan.core.errors import DataUnavailable

START = date(2008, 1, 1)


def test_first_fetch_writes_cache_and_meta(cache_dir):
    src = FakeSource(make_daily(end="2026-12-18"))
    md = MarketData(src, cache_dir, now=Clock(et(2026, 12, 18, 18)))

    r = md.update_prices("nvda", START)

    assert r.action == "full"
    assert r.last == date(2026, 12, 18)
    assert (cache_dir / "NVDA_prices.parquet").exists()
    meta = md.read_meta("NVDA")
    assert meta["requested_start"] == "2008-01-01"
    assert meta["last_date"] == "2026-12-18"
    assert list(md.prices("NVDA").columns) == ["open", "high", "low", "close", "volume"]
    assert not list(cache_dir.glob("*.tmp")), "temp files must be renamed into place"


def test_second_run_after_same_close_uses_cache_without_network(cache_dir):
    src = FakeSource(make_daily(end="2026-12-18"))
    clock = Clock(et(2026, 12, 18, 17))
    md = MarketData(src, cache_dir, now=clock)
    md.update_prices("NVDA", START)

    clock.now = et(2026, 12, 18, 23)
    r = md.update_prices("NVDA", START)

    assert r.action == "cache"
    assert len(src.daily_calls()) == 1


def test_morning_fetch_is_refreshed_after_the_close(cache_dir):
    src = FakeSource(make_daily(end="2026-12-18"))
    clock = Clock(et(2026, 12, 18, 10))  # market open: today's bar is partial
    md = MarketData(src, cache_dir, now=clock)

    r = md.update_prices("NVDA", START)
    assert r.last == date(2026, 12, 17), "today's partial bar is dropped while the market is open"

    clock.now = et(2026, 12, 18, 17)
    r = md.update_prices("NVDA", START)
    assert r.action == "tail"
    assert r.last == date(2026, 12, 18)


def test_next_day_downloads_only_the_tail(cache_dir):
    full = make_daily(end="2026-12-21")
    src = FakeSource(full[full.index <= "2026-12-18"])
    clock = Clock(et(2026, 12, 18, 18))
    md = MarketData(src, cache_dir, now=clock)
    md.update_prices("NVDA", START)

    src.frame = full
    clock.now = et(2026, 12, 21, 18)
    r = md.update_prices("NVDA", START)

    assert r.action == "tail"
    assert r.last == date(2026, 12, 21)
    tail_start = src.daily_calls()[-1][2]
    assert tail_start == date(2026, 12, 11), "tail starts one week before the last cached day"
    pd.testing.assert_frame_equal(
        md.prices("NVDA"), full[["open", "high", "low", "close", "volume"]], check_freq=False
    )


def test_split_in_tail_refetches_full_history(cache_dir):
    before = make_daily(end="2026-12-18")
    src = FakeSource(before)
    clock = Clock(et(2026, 12, 18, 18))
    md = MarketData(src, cache_dir, now=clock)
    md.update_prices("NVDA", START)

    # A 4:1 split on Dec 21: Yahoo divides all earlier prices by 4.
    after = make_daily(end="2026-12-21", splits={"2026-12-21": 4.0})
    after.loc[after.index < "2026-12-21", ["open", "high", "low", "close"]] /= 4
    src.frame = after
    clock.now = et(2026, 12, 21, 18)
    r = md.update_prices("NVDA", START)

    assert r.action == "full"
    assert any("split on 2026-12-21" in w for w in r.warnings)
    assert src.daily_calls()[-1][2] == START
    assert md.prices("NVDA")["close"].iloc[0] == pytest.approx(after["close"].iloc[0])
    assert md.read_meta("NVDA")["last_split"] == "2026-12-21"

    # The split is now known: the next tail must not trigger another full refetch.
    clock.now = et(2026, 12, 22, 18)
    md.update_prices("NVDA", START)
    assert src.daily_calls()[-1][2] != START


def test_changed_overlap_prices_refetch_full_history(cache_dir):
    src = FakeSource(make_daily(end="2026-12-18"))
    clock = Clock(et(2026, 12, 18, 18))
    md = MarketData(src, cache_dir, now=clock)
    md.update_prices("NVDA", START)

    changed = make_daily(end="2026-12-21")
    changed[["open", "high", "low", "close"]] *= 1.02
    src.frame = changed
    clock.now = et(2026, 12, 21, 18)
    r = md.update_prices("NVDA", START)

    assert any("no longer matches" in w for w in r.warnings)
    assert src.daily_calls()[-1][2] == START


def test_earlier_start_or_force_refetches(cache_dir):
    src = FakeSource(make_daily(start="2005-01-03", end="2026-12-18"))
    clock = Clock(et(2026, 12, 18, 18))
    md = MarketData(src, cache_dir, now=clock)
    md.update_prices("NVDA", START)

    r = md.update_prices("NVDA", date(2006, 1, 1))
    assert r.action == "full" and r.first == date(2006, 1, 2)

    r = md.update_prices("NVDA", date(2006, 1, 1), force=True)
    assert r.action == "full"
    assert len(src.daily_calls()) == 3


def test_zero_volume_rows_are_dropped(cache_dir):
    df = make_daily(end="2026-12-18")
    df.loc[pd.Timestamp("2020-03-16"), "volume"] = 0
    md = MarketData(FakeSource(df), cache_dir, now=Clock(et(2026, 12, 18, 18)))
    md.update_prices("NVDA", START)
    assert pd.Timestamp("2020-03-16") not in md.prices("NVDA").index


def test_unknown_ticker_fails_clearly(cache_dir):
    empty = make_daily().iloc[0:0]
    md = MarketData(FakeSource(empty), cache_dir, now=Clock(et(2026, 12, 18, 18)))
    with pytest.raises(DataUnavailable, match="no price data"):
        md.update_prices("NOPE", START)


def test_shares_are_split_adjusted_and_cached_daily(cache_dir):
    shares = pd.DataFrame(
        {"shares": [1_000.0, 1_100.0], "source": ["history", "history"]},
        index=pd.DatetimeIndex(["2020-01-02", "2025-01-02"], name="date"),
    )
    splits = pd.Series([4.0], index=pd.DatetimeIndex(["2024-06-10"], name="date"))
    src = FakeSource(shares=shares, splits=splits)
    clock = Clock(et(2026, 12, 18, 18))
    md = MarketData(src, cache_dir, now=clock)

    assert md.update_shares("NVDA", START) == "history"
    assert md.shares("NVDA")["shares"].tolist() == [4_000.0, 1_100.0]

    md.update_shares("NVDA", START)
    assert sum(c[0] == "shares" for c in src.calls) == 1, "second call the same evening is cached"


def test_earnings_cached_with_future_flag(cache_dir):
    src = FakeSource(earnings=["2026-08-27", "2026-11-19", "2027-02-25"])
    md = MarketData(src, cache_dir, now=Clock(et(2026, 12, 18, 18)))
    assert md.update_earnings("NVDA") == 3
    df = pd.read_parquet(cache_dir / "NVDA_earnings.parquet")
    assert df["is_future"].tolist() == [False, False, True]


def test_meta_keeps_all_sections(cache_dir):
    src = FakeSource(earnings=["2027-02-25"])
    md = MarketData(src, cache_dir, now=Clock(et(2026, 12, 18, 18)))
    md.update_prices("NVDA", START)
    md.update_shares("NVDA", START)
    md.update_earnings("NVDA")
    meta = md.read_meta("NVDA")
    assert {"fetched_at", "shares_fetched_at", "earnings_fetched_at", "last_date"} <= set(meta)
