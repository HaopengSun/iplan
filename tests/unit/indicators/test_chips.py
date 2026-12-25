from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import et, make_daily
from iplan.core.bars import to_weekly
from iplan.core.errors import DataUnavailable
from iplan.indicators.chips.grid import PriceGrid, bucket_of
from iplan.indicators.chips.peaks import (
    PeakParams,
    find_peaks,
    pick_support,
    profit_ratio,
    rebin,
    supports,
)
from iplan.indicators.chips.spread import spread_volume
from iplan.indicators.chips.volume_profile import ChipAParams, VolumeProfile

PCT = 0.005
NOW = et(2027, 1, 4)


def _day_frame(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    """Rows of (low, high, close, volume)."""
    df = pd.DataFrame(rows, columns=["low", "high", "close", "volume"], dtype="float64")
    df["open"] = df["close"]
    df.index = pd.bdate_range("2024-01-01", periods=len(df), name="date")
    return df


def _model(daily: pd.DataFrame, months: int = 36):
    weekly = to_weekly(daily, now=NOW)
    return weekly, VolumeProfile(ChipAParams(lookback_months=months)).snapshots(daily, weekly.index)


def _bumps(*bumps: tuple[float, float]) -> tuple[PriceGrid, np.ndarray]:
    """A distribution made of (price, weight) bumps, each about 1% wide."""
    k0 = int(bucket_of(np.array(50.0), PCT))
    grid = PriceGrid(PCT, k0, 350)
    mass = np.zeros(grid.size)
    for price, weight in bumps:
        shape = np.exp(-0.5 * (np.log(grid.centres / price) / 0.01) ** 2)
        mass += weight * shape / shape.sum()
    return grid, mass


# -- spreading ------------------------------------------------------------------


def test_buckets_do_not_depend_on_the_data():
    a, _ = spread_volume(_day_frame([(99, 101, 100, 1)]), PCT)
    b, _ = spread_volume(_day_frame([(99, 101, 100, 1), (5, 900, 400, 1)]), PCT)
    offset = a.k0 - b.k0
    np.testing.assert_allclose(a.edges, b.edges[offset : offset + a.size + 1], rtol=1e-12)
    np.testing.assert_allclose(a.edges[1:] / a.edges[:-1], 1 + PCT)


day_rows = st.lists(
    st.tuples(st.floats(0.5, 500), st.floats(0, 0.3), st.floats(0, 1), st.floats(1, 1e10)).map(
        lambda t: (t[0], t[0] * (1 + t[1]), t[0] * (1 + t[1] * t[2]), t[3])
    ),
    min_size=1,
    max_size=20,
)


@given(day_rows)
def test_each_day_keeps_its_volume_inside_its_range(rows):
    daily = _day_frame(rows)
    grid, spread = spread_volume(daily, PCT)
    dense = spread.toarray()
    np.testing.assert_allclose(dense.sum(axis=1), daily["volume"], rtol=1e-9)
    assert (dense >= -1e-6 * daily["volume"].to_numpy()[:, None]).all()
    edges = grid.edges
    for row, low, high in zip(dense, daily["low"], daily["high"], strict=True):
        used = np.flatnonzero(row)
        assert edges[used[0]] <= low * (1 + 1e-9)
        assert edges[used[-1] + 1] >= high * (1 - 1e-9)


def test_spread_matches_a_sampled_triangle():
    low, high, close = 90.0, 120.0, 114.0
    grid, spread = spread_volume(_day_frame([(low, high, close, 1)]), PCT)
    draws = np.random.default_rng(0).triangular(low, (low + high + close) / 3, high, 400_000)
    expected, _ = np.histogram(draws, bins=grid.edges)
    np.testing.assert_allclose(spread.toarray()[0], expected / len(draws), atol=1e-3)


def test_day_without_a_range_uses_one_bucket():
    _, spread = spread_volume(_day_frame([(100, 100, 100, 7)]), PCT)
    assert spread.toarray().tolist() == [[7.0]]


# -- model A --------------------------------------------------------------------


@settings(deadline=None, max_examples=15)
@given(st.integers(1, 40))
def test_window_volume_is_conserved(months):
    daily = make_daily(start="2023-01-02")
    weekly, snaps = _model(daily, months)
    for i in (0, len(weekly) // 2, len(weekly) - 1):
        end = weekly.index[i]
        inside = (daily.index > end - pd.DateOffset(months=months)) & (daily.index <= end)
        assert snaps.mass[i].sum() == pytest.approx(daily["volume"][inside].sum(), rel=1e-5)


def test_warm_starts_once_the_window_is_full():
    weekly, snaps = _model(make_daily(start="2024-01-01"), 12)
    first = weekly.index[snaps.warm][0]
    assert first == pd.Timestamp("2025-01-03")
    assert snaps.warm[weekly.index >= first].all()


@settings(deadline=None, max_examples=20)
@given(cut=st.integers(5, 150), later=st.floats(0.05, 20))
def test_the_future_never_changes_the_past(cut, later):
    """No lookahead: later prices, however extreme, leave earlier weeks identical."""
    daily = make_daily(start="2023-01-02")
    weeks = to_weekly(daily, now=NOW).index
    end = weeks[cut]
    prices = ["open", "high", "low", "close"]
    daily.loc[daily.index > end, prices] *= later

    full_weekly, full = _model(daily, 12)
    cut_weekly, short = _model(daily[daily.index <= end], 12)
    n = len(cut_weekly)
    offset = short.grid.k0 - full.grid.k0
    np.testing.assert_array_equal(full.mass[:n, offset : offset + short.grid.size], short.mass)
    pd.testing.assert_frame_equal(
        supports(full, full_weekly["close"]).iloc[:n], supports(short, cut_weekly["close"])
    )


def test_row_at_uses_the_last_completed_week():
    weekly, snaps = _model(make_daily(start="2026-01-05"))
    assert weekly.index[snaps.row_at(pd.Timestamp("2026-06-10"))] == pd.Timestamp("2026-06-05")
    assert weekly.index[snaps.row_at(pd.Timestamp("2026-06-12"))] == pd.Timestamp("2026-06-12")
    with pytest.raises(DataUnavailable):
        snaps.row_at(pd.Timestamp("2025-12-31"))


# -- peaks ----------------------------------------------------------------------


def test_flat_price_gives_one_peak():
    weekly, snaps = _model(_day_frame([(99.5, 100.5, 100, 1000)] * 20))
    (peak,) = find_peaks(snaps.grid, snaps.mass[-1], close=105)
    assert peak.price == pytest.approx(100, rel=0.003)
    assert peak.strength == pytest.approx(1)


def test_two_price_regimes_give_two_peaks():
    days = [(99, 101, 100, 1000)] * 30 + [(119, 121, 120, 1000)] * 20
    _, snaps = _model(_day_frame(days))
    peaks = find_peaks(snaps.grid, snaps.mass[-1], close=125)
    assert [k.price for k in peaks] == pytest.approx([100, 120], rel=0.005)
    assert [k.strength for k in peaks] == pytest.approx([0.6, 0.4], abs=0.01)
    assert peaks[0].problem == "too far below"
    assert pick_support(peaks) is peaks[1]


def test_even_volume_has_no_false_peaks():
    """Buckets that don't line up with the fixed grid must not create a comb of peaks."""
    grid = PriceGrid(PCT, 900, 139)
    edges, coarse = rebin(grid, np.ones(139), 100)
    assert coarse.sum() == pytest.approx(139)
    np.testing.assert_allclose(coarse, 1.39)
    assert len(find_peaks(grid, np.ones(139), close=1000)) <= 1


def test_each_rule_rejects_with_its_reason():
    grid, mass = _bumps((70, 30), (95, 40), (110, 25), (88, 12))
    params = PeakParams(min_strength=0.15)
    found = {round(k.price): k.problem for k in find_peaks(grid, mass, 100, params)}
    assert found == {70: "too far below", 95: None, 110: "above close", 88: "too weak"}


def test_strongest_qualifying_peak_is_the_support():
    grid, mass = _bumps((90, 60), (97, 40))
    best = pick_support(find_peaks(grid, mass, close=100))
    assert best is not None and best.price == pytest.approx(90, rel=0.003)
    near = pick_support(find_peaks(grid, mass, close=100, params=PeakParams(max_dist=0.05)))
    assert near is not None and near.price == pytest.approx(97, rel=0.003)


def test_small_bumps_are_not_peaks():
    grid, mass = _bumps((90, 95), (97, 5))
    assert len(find_peaks(grid, mass, close=100)) == 1
    assert len(find_peaks(grid, mass, close=100, params=PeakParams(prominence=0.02))) == 2


def test_empty_distribution():
    grid = PriceGrid(PCT, 900, 10)
    assert find_peaks(grid, np.zeros(10), close=100) == []
    assert np.isnan(profit_ratio(grid, np.zeros(10), 100))


def test_profit_ratio():
    grid, mass = _bumps((80, 70), (120, 30))
    assert profit_ratio(grid, mass, 100) == pytest.approx(0.7, abs=1e-3)
    assert profit_ratio(grid, mass, 1) == 0
    assert profit_ratio(grid, mass, 1e6) == 1


def test_supports_needs_matching_weeks():
    weekly, snaps = _model(make_daily(start="2026-01-05"))
    with pytest.raises(ValueError):
        supports(snaps, weekly["close"].iloc[1:])


def test_speed():
    daily = make_daily()  # about 19 years
    t0 = time.perf_counter()
    weekly, snaps = _model(daily)
    supports(snaps, weekly["close"])
    assert time.perf_counter() - t0 < 5
