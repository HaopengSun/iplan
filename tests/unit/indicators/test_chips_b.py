from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import et, make_daily
from iplan.core.bars import to_weekly
from iplan.core.data.shares import clean_shares
from iplan.core.errors import DataUnavailable
from iplan.indicators import Bars, IndicatorCache, IndicatorSpec, compute
from iplan.indicators.chips.grid import PriceGrid
from iplan.indicators.chips.peaks import average_cost, find_peaks, rebin, supports
from iplan.indicators.chips.turnover_decay import ChipBParams, TurnoverDecay

NOW = et(2027, 1, 4)


def _shares(*counts: float, start: str = "2015-01-02", freq: str = "QS") -> pd.DataFrame:
    index = pd.date_range(start, periods=len(counts), freq=freq, name="date")
    return pd.DataFrame({"shares": list(counts), "source": "history"}, index=index)


def _days(*days: tuple[float, float]) -> pd.DataFrame:
    """Days of (price, volume) that each trade at a single price."""
    index = pd.bdate_range("2024-01-01", periods=len(days), name="date")
    df = pd.DataFrame({"close": [d[0] for d in days], "volume": [d[1] for d in days]}, index=index)
    return df.assign(open=df["close"], high=df["close"], low=df["close"]).astype("float64")


def _last(daily: pd.DataFrame, shares: pd.DataFrame, decay: float = 1.0) -> dict[int, float]:
    """The final distribution as {price: share of chips}."""
    model = TurnoverDecay(shares, ChipBParams(decay=decay))
    snaps = model.snapshots(daily, daily.index[-1:])
    held = np.flatnonzero(snaps.mass[0])
    return {round(snaps.grid.centres[i]): float(snaps.mass[0][i]) for i in held}


# -- the model ------------------------------------------------------------------


def test_traded_shares_move_to_the_new_price():
    chips = _last(_days((100, 500), (110, 100)), _shares(1000))
    assert chips == pytest.approx({100: 0.9, 110: 0.1})


def test_old_chips_fade_evenly():
    chips = _last(_days((100, 1), (110, 500), (120, 500)), _shares(1000))
    assert chips == pytest.approx({100: 0.25, 110: 0.25, 120: 0.5})


@pytest.mark.parametrize("volume", [1000, 5000])
def test_full_turnover_moves_every_chip(volume):
    chips = _last(_days((100, 500), (110, volume)), _shares(1000))
    assert chips == pytest.approx({110: 1.0})


def test_higher_decay_fades_old_chips_faster():
    daily = _days((100, 500), (110, 100))
    assert _last(daily, _shares(1000), decay=2) == pytest.approx({100: 0.8, 110: 0.2})
    assert _last(daily, _shares(1000), decay=0.5) == pytest.approx({100: 0.95, 110: 0.05})


@settings(deadline=None, max_examples=20)
@given(decay=st.floats(0.01, 20), count=st.floats(1e6, 1e11))
def test_chips_always_add_up_to_one(decay, count):
    daily = make_daily(start="2025-01-02")
    weeks = to_weekly(daily, now=NOW).index
    snaps = TurnoverDecay(_shares(count), ChipBParams(decay=decay)).snapshots(daily, weeks)
    np.testing.assert_allclose(snaps.mass.sum(axis=1), 1, rtol=1e-5)
    assert (snaps.mass >= 0).all()


@settings(deadline=None, max_examples=20)
@given(cut=st.integers(5, 150), later=st.floats(0.05, 20))
def test_the_future_never_changes_the_past(cut, later):
    """No lookahead: later prices and share reports leave earlier weeks identical."""
    daily = make_daily(start="2023-01-02")
    shares = _shares(*np.linspace(4e8, 6e8, 20), start="2022-10-01")
    end = to_weekly(daily, now=NOW).index[cut]
    daily.loc[daily.index > end, ["open", "high", "low", "close"]] *= later
    shares.loc[shares.index > end, "shares"] *= later

    def run(d, s):
        weekly = to_weekly(d, now=NOW)
        snaps = TurnoverDecay(s).snapshots(d, weekly.index)
        return snaps, supports(snaps, weekly["close"])

    full, full_supports = run(daily, shares)
    short, short_supports = run(daily[daily.index <= end], shares[shares.index <= end])
    n, offset = len(short.week_ends), short.grid.k0 - full.grid.k0
    np.testing.assert_array_equal(full.mass[:n, offset : offset + short.grid.size], short.mass)
    pd.testing.assert_frame_equal(full_supports.iloc[:n], short_supports)


def test_warm_once_the_starting_guess_has_faded():
    # Half the company trades each day: 5 days leave 3.1% of the first day's guess.
    daily = _days(*[(100, 500)] * 10)
    warm = TurnoverDecay(_shares(1000)).snapshots(daily, daily.index).warm
    assert warm.tolist() == [False] * 5 + [True] * 5


# -- share counts ---------------------------------------------------------------


def test_one_wrong_count_is_ignored():
    for i in range(1, 6):
        counts = [100.0] * 6
        counts[i] = 963.0
        assert clean_shares(_shares(*counts))["shares"].tolist() == [100.0] * 6


def test_a_real_change_is_kept_one_report_later():
    assert clean_shares(_shares(100, 100, 150, 150))["shares"].tolist() == [100, 100, 100, 150]
    assert clean_shares(_shares(100))["shares"].tolist() == [100]
    assert clean_shares(_shares()).empty


def test_missing_share_counts_are_an_error():
    bars = Bars.from_daily("NVDA", make_daily(start="2026-01-05"), now=NOW)
    with pytest.raises(DataUnavailable, match="share counts"):
        compute([IndicatorSpec.of("chips_b")], bars)


def test_new_share_counts_recalculate_b_but_not_a(tmp_path):
    daily = make_daily(start="2026-01-05")
    a, b = IndicatorSpec.of("chips_a"), IndicatorSpec.of("chips_b")
    cache = IndicatorCache(tmp_path)

    def run(count):
        out = compute([a, b], Bars.from_daily("X", daily, now=NOW, shares=_shares(count)), cache)
        return out, {p.name for p in tmp_path.iterdir()}

    first, files = run(1e9)
    again, same_files = run(1e9)
    assert files == same_files
    np.testing.assert_array_equal(first[b].mass, again[b].mass)
    changed, new_files = run(5e8)
    assert {f for f in files if "chips_a" in f} == {f for f in new_files if "chips_a" in f}
    assert len(new_files) == 2 and files != new_files
    assert not np.array_equal(first[b].mass, changed[b].mass)


# -- peaks with a long thin tail ------------------------------------------------


def test_almost_vanished_chips_do_not_blur_the_zoom():
    grid = PriceGrid(0.005, 0, 1500)
    mass = np.full(1500, 1e-9)
    mass[1000:1050] = 1.0
    edges, _ = rebin(grid, mass, 100)
    assert edges[0] == pytest.approx(grid.edges[1000])
    assert edges[-1] == pytest.approx(grid.edges[1050])


def test_close_clusters_stay_separate_after_a_long_history():
    grid = PriceGrid(0.005, 0, 1500)
    logs = np.log(grid.centres)
    mass = np.full(1500, 1e-8)
    for price, weight in ((400, 0.6), (430, 0.4)):
        mass += weight * np.exp(-0.5 * ((logs - np.log(price)) / 0.01) ** 2)
    prices = [k.price for k in find_peaks(grid, mass, close=450)]
    assert prices == pytest.approx([400, 430], rel=0.005)


def test_average_cost():
    grid = PriceGrid(0.005, 900, 3)
    assert average_cost(grid, np.array([1.0, 0, 3.0])) == pytest.approx(
        (grid.centres[0] + 3 * grid.centres[2]) / 4
    )
    assert np.isnan(average_cost(grid, np.zeros(3)))
