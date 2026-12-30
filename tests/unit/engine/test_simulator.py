"""Fills, exits and timing on small hand-made prices, where the right answer is known.

Weeks start on Monday 2024-01-01. Every setup here buys at 100 with the stop at 97 (R = 3).
"""

from __future__ import annotations

import pandas as pd
import pytest

from conftest import et
from iplan.core.errors import StrategyError
from iplan.engine.context import Market
from iplan.engine.entries import Confirm, Touch
from iplan.engine.exits import HoldTrend, RTarget, SellStrength, TimeOnly
from iplan.engine.simulator import find_setups, simulate
from iplan.engine.types import Setup
from iplan.indicators.base import Bars

FLAT = (105, 106, 104, 105)  # open, high, low, close: far from the order and the stop
HELD = (101, 102, 100.5, 101)
SETUP = Setup(100.0, 97.0, valid_weeks=2)


def week(*changes: tuple[int, tuple], base=FLAT) -> list[tuple]:
    """Five days of `base`, with some days replaced: (0, bar) is Monday."""
    days = [base] * 5
    for i, bar in changes:
        days[i] = bar
    return days


def market(*weeks: list[tuple], earnings: list[str] | None = None) -> Market:
    rows = [day for w in weeks for day in w]
    index = pd.bdate_range("2024-01-01", periods=len(rows), name="date")
    daily = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=index, dtype=float)
    daily["volume"] = 1000.0
    dates = pd.DatetimeIndex(pd.to_datetime(earnings)) if earnings else None
    return Market(Bars.from_daily("TEST", daily, now=et(2030, 1, 1)), earnings=dates)


def run(m: Market, entry=None, exit_=None, setups=None, cost_bps=0.0):
    return simulate(m, setups or {0: SETUP}, entry or Touch(), exit_ or TimeOnly(), cost_bps)


BUY = (102, 103, 99, 102)  # dips through 100


# -- entries -------------------------------------------------------------------


def test_touch_fills_at_the_level():
    [t] = run(market(week(), week((2, BUY), base=HELD))).trades
    assert (t.entry_price, t.entry_date) == (100.0, pd.Timestamp("2024-01-10"))
    assert t.setup_date == pd.Timestamp("2024-01-05")


def test_touch_fills_a_gap_down_at_the_open():
    [t] = run(market(week(), week((1, (98.5, 101, 98, 101)), base=HELD))).trades
    assert t.entry_price == 98.5


def test_an_order_never_fills_in_the_week_of_its_setup():
    sim = run(market(week((4, BUY)), week(), week()))
    assert not sim.trades and sim.orders["expired"] == 1


def test_a_price_that_never_comes_down_expires_after_valid_weeks():
    sim = run(market(week(), week(), week(), week((0, BUY))))
    assert not sim.trades
    assert sim.orders == {"placed": 1, "expired": 1}


def test_opening_below_the_stop_is_skipped():
    sim = run(market(week(), week((0, (96, 101, 95, 101)), base=HELD)))
    assert not sim.trades and sim.orders["gap_through"] == 1


def test_confirm_needs_a_dip_and_a_close_back_above_then_buys_the_next_open():
    dip_only = week((4, (101, 101, 98, 99)), base=HELD)
    recovered = week((2, (101, 101, 99, 100)), base=HELD)
    m = market(week(), dip_only, recovered, week((0, (103, 104, 102, 103)), base=HELD))
    [t] = run(m, Confirm()).trades
    assert (t.entry_price, t.entry_date) == (103.0, pd.Timestamp("2024-01-22"))


def test_confirm_order_is_cancelled_when_the_level_breaks():
    sim = run(market(week(), week((4, (98, 98, 95, 96)), base=HELD), week()), Confirm())
    assert not sim.trades and sim.orders["invalidated"] == 1


def test_an_order_still_waiting_at_the_end_is_counted():
    assert run(market(week(), week())).orders["waiting"] == 1


# -- exits ---------------------------------------------------------------------

ALL_EXITS = [HoldTrend(), SellStrength(), RTarget(), TimeOnly()]


@pytest.mark.parametrize("exit_", ALL_EXITS, ids=lambda e: e.name)
def test_every_rule_stops_at_the_next_open_after_a_weekly_close_below_the_stop(exit_):
    crash = week((1, (98, 98, 90, 92)), (4, (96, 97, 95, 96)), base=HELD)
    m = market(week(), week((0, BUY), base=HELD), crash, week((0, (94, 95, 93, 94))))
    [t] = run(m, exit_=exit_).trades
    # Tuesday's low of 90 doesn't count; only Friday's close of 96 does.
    assert (t.exit_reason, t.exit_price) == ("stop", 94.0)
    assert t.exit_date == pd.Timestamp("2024-01-22")
    assert t.r_multiple == pytest.approx(-2.0)


def test_target_sells_at_the_target_or_at_a_higher_open():
    bought = week((0, BUY), base=HELD)
    touched = market(week(), bought, week((1, (105, 107, 104, 105)), base=HELD))
    [t] = run(touched, exit_=RTarget()).trades
    assert (t.exit_reason, t.exit_price, t.r_multiple) == ("target", 106.0, pytest.approx(2.0))
    gapped = market(week(), bought, week((1, (110, 111, 109, 110)), base=HELD))
    [t] = run(gapped, exit_=RTarget()).trades
    assert t.exit_price == 110.0


def test_the_high_on_the_day_of_the_buy_does_not_count():
    m = market(week(), week((0, (105, 125, 99, 101)), base=HELD), week(base=HELD))
    for exit_ in (RTarget(), SellStrength()):
        [t] = run(m, exit_=exit_).trades
        assert t.open_at_end
    [t] = run(m, exit_=HoldTrend(max_weeks=1)).trades
    assert t.exit_reason == "time", "2R was not reached either"


def test_the_high_on_the_day_of_the_buy_does_not_count_after_buying_at_the_open_either():
    recovered = week((2, (101, 101, 99, 100)), base=HELD)
    m = market(week(), recovered, week((0, (101, 130, 100.5, 101)), base=HELD))
    [t] = run(m, Confirm(), RTarget()).trades
    assert t.entry_date == pd.Timestamp("2024-01-15") and t.open_at_end


def test_an_earlier_target_beats_a_stop_in_the_same_week():
    both = week((1, (105, 107, 104, 105)), (4, (96, 97, 95, 96)), base=HELD)
    [t] = run(market(week(), week((0, BUY), base=HELD), both), exit_=RTarget()).trades
    assert t.exit_reason == "target"


def test_sell_strength_takes_20_percent():
    m = market(week(), week((0, BUY), base=HELD), week((3, (118, 121, 117, 119)), base=HELD))
    [t] = run(m, exit_=SellStrength()).trades
    assert (t.exit_price, t.pct_return) == (pytest.approx(120.0), pytest.approx(0.20))


def test_time_limit_sells_at_the_close_of_the_last_week():
    held = [week(base=HELD) for _ in range(4)]
    m = market(week(), week((3, BUY), base=HELD), *held)
    [t] = run(m, exit_=TimeOnly(max_weeks=3)).trades
    assert (t.exit_reason, t.weeks_held, t.exit_price) == ("time", 3, 101.0)
    assert t.exit_date == pd.Timestamp("2024-02-02"), "3 full weeks after the week of the buy"


def flat_week(price: float) -> list[tuple]:
    return week(base=(price, price, price, price))


def test_hold_trend_ignores_the_average_until_2r_then_sells_on_a_break():
    bought = week((0, BUY), base=HELD)
    rule = HoldTrend(ma=2, max_weeks=20)
    # 104 -> 101 closes below the 2-week average, but the price never reached 106.
    quiet = market(week(), bought, flat_week(104), flat_week(101), flat_week(101))
    [t] = run(quiet, exit_=rule).trades
    assert t.open_at_end
    # Up to 140, then a close of 128 below the average of 134: sold at the next open.
    ran = market(week(), bought, flat_week(110), flat_week(140), flat_week(128), flat_week(127))
    [t] = run(ran, exit_=rule).trades
    assert (t.exit_reason, t.exit_price) == ("trend_break", 127.0)


def test_hold_trend_protects_the_entry_price_after_2r():
    m = market(week(), week((0, BUY), base=HELD), flat_week(107), flat_week(99), flat_week(98.5))
    [t] = run(m, exit_=HoldTrend(ma=2)).trades
    assert (t.exit_reason, t.exit_price) == ("back_to_entry", 98.5)


def test_hold_trend_has_no_time_limit_once_2r_was_reached():
    rising = [flat_week(107 + i) for i in range(6)]
    m = market(week(), week((0, BUY), base=HELD), *rising)
    [t] = run(m, exit_=HoldTrend(ma=2, max_weeks=2)).trades
    assert t.open_at_end


# -- bookkeeping ---------------------------------------------------------------


def test_costs_are_taken_from_both_sides():
    m = market(week(), week((0, BUY), base=HELD), week((1, (105, 107, 104, 105)), base=HELD))
    [t] = run(m, exit_=RTarget(), cost_bps=10).trades
    paid, received = 100 * 1.001, 106 * 0.999
    assert t.pct_return == pytest.approx(received / paid - 1)
    assert t.r_multiple == pytest.approx((received - paid) / 3)


def test_one_position_at_a_time():
    m = market(week(), *[week((1, BUY), base=HELD) for _ in range(4)])
    sim = run(m, setups={i: SETUP for i in range(5)})
    assert len(sim.trades) == 1 and sim.orders["placed"] == 1
    assert sim.trades[0].open_at_end and sim.trades[0].exit_price == 101.0


def test_cooldown_blocks_the_failed_level_but_not_another_one():
    crash = week((4, (96, 97, 95, 96)), base=HELD)
    weeks = [week(), week((0, BUY), base=HELD), crash, *[week() for _ in range(4)]]

    def second_order(level: float, at_week: int) -> bool:
        again = Setup(level, level * 0.97, cooldown_weeks=2)
        return run(market(*weeks), setups={0: SETUP, at_week: again}).orders["placed"] == 2

    assert not second_order(102.0, 4), "within 3% of 100, 2 weeks after the stop"
    assert second_order(102.0, 5), "the wait is over"
    assert second_order(104.0, 4), "another level"


def test_earnings_tag():
    weeks = [week(), week((0, BUY), base=HELD), *[week(base=HELD) for _ in range(4)]]
    assert run(market(*weeks, earnings=["2024-01-18"])).trades[0].earnings_in_window
    assert not run(market(*weeks, earnings=["2024-01-30"])).trades[0].earnings_in_window
    assert not run(market(*weeks)).trades[0].earnings_in_window


def test_an_unfinished_last_week_has_no_weekly_decision():
    m = market(week(), week((0, BUY), base=HELD), week(base=HELD))
    daily = m.bars.daily.iloc[:-2].copy()
    daily.iloc[-1] = [90, 90, 90, 90, 1000]  # Wednesday, far below the stop
    cut = Market(Bars.from_daily("TEST", daily, now=et(2024, 1, 17)))
    [t] = run(cut).trades
    assert t.open_at_end and t.exit_price == 90.0


# -- setups and context ----------------------------------------------------------


def test_find_setups_asks_once_per_week_from_the_start_date():
    m = market(*[week() for _ in range(4)])
    seen = []

    def setup(ctx):
        seen.append(ctx.date)
        assert ctx.weekly.index[-1] == ctx.date and len(ctx.weekly) == len(seen) + 1
        return SETUP if len(seen) == 2 else None

    assert find_setups(m, setup, pd.Timestamp("2024-01-08").date()) == {2: SETUP}
    assert len(seen) == 3


def test_bad_setups_are_errors():
    for order, stop, weeks in ((100, 100, 4), (100, 0, 4), (float("nan"), 97, 4), (100, 97, 0)):
        with pytest.raises(StrategyError):
            Setup(order, stop, valid_weeks=weeks)


def _trend(step: float, weeks: int = 30, start: str = "2024-01-01") -> Bars:
    index = pd.bdate_range(start, periods=weeks * 5, name="date")
    close = pd.Series(100.0 + step * pd.RangeIndex(len(index)), index=index)
    daily = pd.DataFrame({c: close for c in ("open", "high", "low", "close")})
    return Bars.from_daily("IDX", daily.assign(volume=1.0), now=et(2030, 1, 1))


def test_index_uptrend():
    stock = _trend(0.1)
    assert Market(stock, _trend(0.1)).at(29).index_uptrend()
    assert not Market(stock, _trend(-0.1)).at(29).index_uptrend()
    assert not Market(stock, _trend(0.1)).at(10).index_uptrend(), "no 20-week average yet"
    assert not Market(stock, _trend(0.1, weeks=27)).at(29).index_uptrend(), "index data too old"
    with pytest.raises(StrategyError, match="sector index"):
        Market(stock).at(29).index_uptrend()


def test_an_indicator_must_be_requested():
    with pytest.raises(StrategyError, match="chips_a was not requested"):
        market(week()).at(0).support("chips_a")
