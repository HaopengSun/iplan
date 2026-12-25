from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import et, make_daily
from iplan.core.errors import ConfigError
from iplan.indicators import Bars, IndicatorCache, IndicatorSpec, compute
from iplan.indicators.chips.volume_profile import ChipsA
from iplan.indicators.ma import moving_averages

NOW = et(2026, 12, 19)
SPEC = IndicatorSpec.of("chips_a", lookback_months=6)


def _bars(**kw) -> Bars:
    return Bars.from_daily("nvda", make_daily(start="2025-01-02", **kw), now=NOW)


@pytest.fixture
def count(monkeypatch):
    """Counts how often model A is really computed."""
    calls = []
    original = ChipsA.compute

    def spy(self, bars, params):
        calls.append(params)
        return original(self, bars, params)

    monkeypatch.setattr(ChipsA, "compute", spy)
    return calls


def test_moving_averages_need_a_full_window():
    weekly = _bars().weekly
    ma = moving_averages(weekly)
    assert ma["ma20"].iloc[:19].isna().all()
    assert ma["ma20"].iloc[19] == pytest.approx(weekly["close"].iloc[:20].mean())
    assert ma["ma5"].iloc[-1] == pytest.approx(weekly["close"].iloc[-5:].mean())


def test_spec_ignores_parameter_order():
    a = IndicatorSpec.of("x", a=1, b=[2, 3])
    assert a == IndicatorSpec.of("x", b=[2, 3], a=1)
    assert hash(a) == hash(IndicatorSpec.of("x", b=(2, 3), a=1))


def test_compute_returns_each_spec_and_shares_equal_ones(count):
    plain, default = IndicatorSpec.of("chips_a"), IndicatorSpec.of("chips_a", lookback_months=36)
    ma = IndicatorSpec.of("ma", windows=[10, 20])
    out = compute([plain, default, ma], _bars())
    assert out[plain] is out[default]
    assert len(count) == 1, "leaving out a default is the same request"
    assert list(out[ma].columns) == ["ma10", "ma20"]


@pytest.mark.parametrize(
    "spec",
    [
        IndicatorSpec.of("nope"),
        IndicatorSpec.of("chips_a", lookbak=3),
        IndicatorSpec.of("chips_a", lookback_months=0),
        IndicatorSpec.of("ma", windows=[0]),
    ],
)
def test_bad_requests_are_config_errors(spec):
    with pytest.raises(ConfigError):
        compute([spec], _bars())


def test_cache_hit_returns_the_same_result(tmp_path, count):
    cache, bars = IndicatorCache(tmp_path), _bars()
    first = compute([SPEC], bars, cache)[SPEC]
    second = compute([SPEC], bars, cache)[SPEC]
    assert len(count) == 1
    np.testing.assert_array_equal(first.mass, second.mass)
    np.testing.assert_array_equal(first.warm, second.warm)
    assert first.grid == second.grid
    assert first.week_ends.equals(second.week_ends)


def test_cache_misses_when_parameters_or_version_change(tmp_path, count, monkeypatch):
    cache, bars = IndicatorCache(tmp_path), _bars()
    compute([SPEC], bars, cache)
    compute([IndicatorSpec.of("chips_a", lookback_months=7)], bars, cache)
    assert len(count) == 2
    monkeypatch.setattr(ChipsA, "version", 99)
    compute([SPEC], bars, cache)
    assert len(count) == 3


def test_split_rescale_with_the_same_last_date_is_recomputed(tmp_path, count):
    cache, bars = IndicatorCache(tmp_path), _bars()
    compute([SPEC], bars, cache)
    daily = bars.daily.copy()
    daily[["open", "high", "low", "close"]] /= 10
    out = compute([SPEC], Bars.from_daily("NVDA", daily, now=NOW), cache)[SPEC]
    assert len(count) == 2
    assert out.grid.centres.max() < 50
    assert len(list(tmp_path.iterdir())) == 1, "the outdated file is removed"


def test_week_that_completes_without_a_new_bar_is_recomputed(tmp_path, count):
    # Good Friday 2026-04-03: Thursday's bar is the last one both before and after the week ends.
    daily = make_daily(start="2025-01-02", end="2026-04-02")
    cache = IndicatorCache(tmp_path)
    for now, weeks in ((et(2026, 4, 2), 65), (et(2026, 4, 6), 66)):
        out = compute([SPEC], Bars.from_daily("NVDA", daily, now=now), cache)[SPEC]
        assert len(out.week_ends) == weeks
    assert out.week_ends[-1] == pd.Timestamp("2026-04-02")


def test_damaged_cache_file_is_recomputed(tmp_path, count):
    cache, bars = IndicatorCache(tmp_path), _bars()
    compute([SPEC], bars, cache)
    next(tmp_path.iterdir()).write_bytes(b"not a zip")
    compute([SPEC], bars, cache)
    compute([SPEC], bars, cache)
    assert len(count) == 2, "recomputed once, then the repaired file is used"
