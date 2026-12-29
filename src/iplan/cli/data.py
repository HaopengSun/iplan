"""`iplan data ...`: fetch, info, bars, chips."""

from __future__ import annotations

import logging
from datetime import date, datetime

import pandas as pd
import typer
from rich.table import Table

from iplan.cli.common import console, err_console, state
from iplan.core import bars, clock, events, universe
from iplan.core.data.cache import FetchReport, MarketData
from iplan.core.data.source import DataSource
from iplan.core.data.yfinance import YFinanceSource
from iplan.core.errors import ConfigError, IplanError
from iplan.indicators import Bars, IndicatorCache, IndicatorSpec, compute
from iplan.indicators.base import parse_params
from iplan.indicators.chips.peaks import (
    Peak,
    PeakParams,
    average_cost,
    find_peaks,
    pick_support,
    profit_ratio,
    rebin,
    supports,
)
from iplan.indicators.chips.types import ChipSnapshots
from iplan.indicators.ma import moving_averages
from iplan.settings import Settings

log = logging.getLogger(__name__)
app = typer.Typer(no_args_is_help=True)


def make_source(settings: Settings) -> DataSource:
    if settings.data.source == "yfinance":
        return YFinanceSource(
            requests_per_second=settings.data.requests_per_second, retries=settings.data.retries
        )
    raise ConfigError(f"Unknown data source: {settings.data.source}")  # pragma: no cover


def make_market_data(settings: Settings) -> MarketData:
    return MarketData(make_source(settings), settings.cache_dir, now=lambda: clock.now_et())


def default_start(settings: Settings, today: date) -> date:
    years = settings.data.default_years + settings.data.warmup_years
    return (pd.Timestamp(today) - pd.DateOffset(years=years)).date()


def _parse_date(value: datetime | None) -> date | None:
    return value.date() if value else None


@app.command()
def fetch(
    ctx: typer.Context,
    tickers: list[str] = typer.Argument(
        None, help="Tickers to fetch. Default: the watchlist plus its sector indexes."
    ),
    start: datetime | None = typer.Option(
        None, formats=["%Y-%m-%d"], help="First date (default: 15 + 3 warm-up years ago)."
    ),
    force: bool = typer.Option(False, "--force", help="Redownload everything, ignoring the cache."),
) -> None:
    """Download prices, share counts and earnings dates into the local cache."""
    settings = state(ctx).settings
    today = clock.today_et()
    start_date = _parse_date(start) or default_start(settings, today)
    names = [t.upper() for t in tickers] if tickers else _default_tickers(settings)

    md = make_market_data(settings)
    reports: list[tuple[FetchReport, str | None, int | None]] = []
    failed: dict[str, str] = {}
    eligibility = universe.Eligibility()

    for name in names:
        with console.status(f"Fetching {name}..."):
            try:
                report = md.update_prices(name, start_date, force=force)
            except IplanError as e:
                failed[name] = str(e)
                log.error("%s", e)
                continue
            shares_label = _soft(
                name, "share counts", lambda t=name: md.update_shares(t, start_date, force)
            )
            n_earn = _soft(name, "earnings dates", lambda t=name: md.update_earnings(t, force))
        reports.append((report, shares_label, n_earn))
        min_years = settings.data.min_history_years
        eligibility.add(name, universe.history_problem(md.prices(name), today, min_years))

    _print_fetch_table(reports)
    for name, reason in eligibility.skipped.items():
        console.print(f"[yellow]Skipped by other commands:[/yellow] {name}: {reason}")
    for reason in failed.values():
        err_console.print(f"[red]Failed:[/red] {reason}")
    console.print(f"Cache: {settings.cache_dir}")

    if failed:
        raise typer.Exit(3 if len(failed) == len(names) else 1)


def _default_tickers(settings: Settings) -> list[str]:
    out = settings.watchlist_tickers()
    out += [t for t in settings.index_tickers() if t not in out]
    return out


def _soft(ticker: str, what: str, fn):  # type: ignore[no-untyped-def]
    """Run a secondary fetch; on failure warn and carry on (prices are what matter)."""
    try:
        return fn()
    except IplanError as e:
        log.warning("%s: could not fetch %s: %s", ticker, what, e)
        return None
    except Exception as e:  # yfinance parsing errors etc. must not stop a multi-ticker run
        log.warning("%s: could not fetch %s: %s", ticker, what, e)
        return None


def _print_fetch_table(reports: list[tuple[FetchReport, str | None, int | None]]) -> None:
    if not reports:
        return
    table = Table(title="Market data")
    for col, justify in (
        ("Ticker", "left"),
        ("Action", "left"),
        ("Rows", "right"),
        ("From", "left"),
        ("To", "left"),
        ("Shares", "left"),
        ("Earnings", "right"),
        ("Time", "right"),
    ):
        table.add_column(col, justify=justify)  # type: ignore[arg-type]
    for r, shares_label, n_earn in reports:
        table.add_row(
            r.ticker,
            {"cache": "cached", "tail": "updated", "full": "downloaded"}[r.action],
            f"{r.rows:,}",
            str(r.first or "-"),
            str(r.last or "-"),
            shares_label or "[yellow]none[/yellow]",
            "-" if n_earn is None else str(n_earn),
            f"{r.seconds:.2f}s",
        )
    console.print(table)
    for r, _, _ in reports:
        for w in r.warnings:
            console.print(f"[yellow]{r.ticker}:[/yellow] {w}")


@app.command()
def info(
    ctx: typer.Context, ticker: str = typer.Argument(..., help="Ticker in the cache.")
) -> None:
    """Show what the cache holds for one ticker."""
    settings = state(ctx).settings
    md = make_market_data(settings)
    t = ticker.upper()
    meta = md.read_meta(t)
    if meta is None:
        err_console.print(f"[red]{t} is not in the cache.[/red] Run: iplan data fetch {t}")
        raise typer.Exit(3)
    prices = md.prices(t)
    today = clock.today_et()
    earnings = md.earnings(t)
    shares = md.shares(t)
    problem = universe.history_problem(prices, today, settings.data.min_history_years)

    table = Table(show_header=False, title=f"{t} cache")
    table.add_column("Field")
    table.add_column("Value")
    first, last = prices.index[0].date(), prices.index[-1].date()
    table.add_row("Daily bars", f"{len(prices):,} ({first} to {last})")
    table.add_row("History", f"{universe.history_years(prices, today):.1f} years")
    table.add_row("Eligible", "yes" if problem is None else f"no: {problem}")
    table.add_row("Last close", f"{prices['close'].iloc[-1]:.2f}")
    table.add_row("Last split", str(meta.get("last_split") or "none in cached history"))
    shares_text = "none"
    if shares is not None and len(shares):
        shares_text = (
            f"{len(shares)} values, source {shares['source'].iloc[0]}, "
            f"latest {shares['shares'].iloc[-1]:,.0f}"
        )
    table.add_row("Share counts", shares_text)
    earnings_text = "none"
    if earnings is not None and len(earnings):
        upcoming = events.next_earnings(earnings, today) or "unknown"
        earnings_text = f"{len(earnings)} since {events.coverage_start(earnings)}, next {upcoming}"
    table.add_row("Earnings dates", earnings_text)
    table.add_row("Fetched at", str(meta.get("fetched_at")))
    console.print(table)


@app.command("bars")
def show_bars(
    ctx: typer.Context,
    ticker: str = typer.Argument(..., help="Ticker in the cache."),
    weeks: int = typer.Option(10, help="How many recent weeks to show."),
) -> None:
    """Show recent weekly bars with the 5/10/20-week moving averages."""
    settings = state(ctx).settings
    md = make_market_data(settings)
    try:
        daily = md.prices(ticker.upper())
    except IplanError as e:
        err_console.print(f"[red]{e}[/red]")
        raise typer.Exit(e.exit_code) from e
    weekly = bars.to_weekly(daily)
    weekly = weekly.join(moving_averages(weekly)).tail(weeks)

    table = Table(title=f"{ticker.upper()} weekly bars (W-FRI)")
    table.add_column("Week ending")
    for col in ("Open", "High", "Low", "Close", "Volume", "MA5", "MA10", "MA20", "Trend"):
        table.add_column(col, justify="right")
    for d, row in weekly.iterrows():
        up = row["ma5"] > row["ma10"] > row["ma20"]
        table.add_row(
            str(d.date()),
            *(f"{row[c]:.2f}" for c in ("open", "high", "low", "close")),
            f"{row['volume']:,.0f}",
            *("-" if pd.isna(row[c]) else f"{row[c]:.2f}" for c in ("ma5", "ma10", "ma20")),
            "[green]up[/green]" if up else "-",
        )
    console.print(table)


@app.command()
def chips(
    ctx: typer.Context,
    ticker: str = typer.Argument(..., help="Ticker in the cache."),
    on: datetime | None = typer.Option(
        None, "--date", formats=["%Y-%m-%d"], help="Use the last completed week up to this date."
    ),
    model: str = typer.Option(
        "both", help="Chip model: A (volume profile), B (turnover decay) or both."
    ),
    lookback_months: int = typer.Option(36, help="Months of volume counted by model A."),
    decay: float = typer.Option(
        1.0, help="How fast old chips fade in model B; 2 is twice as fast."
    ),
    bins: int = typer.Option(100, help="Price buckets used to look for peaks."),
    max_dist: float = typer.Option(0.15, help="Support is at most this far below the close."),
    min_strength: float = typer.Option(0.08, help="Smallest share of all chips at a support."),
    top: int = typer.Option(5, min=1, help="How many peaks to list."),
    history: int = typer.Option(0, min=0, help="Also show the support of the last N weeks."),
    ma_tol: float = typer.Option(0.02, min=0, help="How close an MA must be to match a support."),
) -> None:
    """Show the chip distribution: price peaks and the support level."""
    settings = state(ctx).settings
    try:
        names = {"A": ["A"], "B": ["B"], "BOTH": ["A", "B"]}.get(model.upper())
        if names is None:
            raise ConfigError(f"Unknown chip model: {model} (use A, B or both)")
        params = parse_params(
            PeakParams,
            "peak",
            {"bins": bins, "max_dist": max_dist, "min_strength": min_strength},
        )
        md = make_market_data(settings)
        data = Bars.from_daily(ticker, md.prices(ticker), shares=md.shares(ticker))
        no_shares = data.shares is None or data.shares.empty
        if len(names) == 2 and no_shares:
            names = ["A"]
            console.print(
                f"[yellow]Model B skipped:[/yellow] no share counts are cached for {data.ticker}."
            )
        specs = {
            "A": IndicatorSpec.of("chips_a", lookback_months=lookback_months),
            "B": IndicatorSpec.of("chips_b", decay=decay),
        }
        ma_spec = IndicatorSpec.of("ma")
        cache = IndicatorCache(settings.cache_dir / "indicators")
        results = compute([ma_spec, *(specs[n] for n in names)], data, cache)
        week = results[specs[names[0]]].row_at(_parse_date(on) or clock.today_et())
    except IplanError as e:
        err_console.print(f"[red]{e}[/red]")
        raise typer.Exit(e.exit_code) from e

    week_end, close = data.weekly.index[week], float(data.weekly["close"].iloc[week])
    console.print(f"[bold]{data.ticker}[/bold] week ending {week_end.date()}, close {close:.2f}")
    for name in names:
        snaps: ChipSnapshots = results[specs[name]]
        if name == "A":
            title = f"Model A: all trading in the last {lookback_months} months"
            not_warm = f"Less than {lookback_months} months of history before this week."
        else:
            title = f"Model B: chips fade as shares change hands, decay {decay:g}"
            not_warm = "Too little trading before this week for model B to settle."
        console.rule(f"[bold]{title}[/bold]", align="left")
        if not snaps.warm[week]:
            console.print(f"[yellow]{not_warm}[/yellow]")
        if name == "B" and data.shares is not None and week_end < data.shares.index.min():
            console.print(
                f"[yellow]Share counts start {data.shares.index.min().date()}; this week uses "
                "the first known count, so it is less reliable.[/yellow]"
            )
        _print_chips(snaps, week, close, params, top)
        if history:
            weeks = slice(max(0, week + 1 - history), week + 1)
            part = ChipSnapshots(
                snaps.grid, snaps.week_ends[weeks], snaps.mass[weeks], snaps.warm[weeks]
            )
            weekly = data.weekly.iloc[weeks]
            table = weekly.join(results[ma_spec]).join(supports(part, weekly["close"], params))
            _print_support_history(table, ma_tol)


def _print_chips(
    snaps: ChipSnapshots, week: int, close: float, params: PeakParams, top: int
) -> None:
    mass = snaps.mass[week]
    peaks = find_peaks(snaps.grid, mass, close, params)
    best = pick_support(peaks)
    console.print(
        f"Chips in profit {profit_ratio(snaps.grid, mass, close):.1%}, "
        f"average cost {average_cost(snaps.grid, mass):.2f}"
    )
    _print_peaks(peaks, best, top)
    _print_histogram(snaps, week, close, best)


def _print_peaks(peaks: list[Peak], best: Peak | None, top: int) -> None:
    table = Table(title="Price peaks, strongest first")
    for col in ("Price", "Strength", "From close"):
        table.add_column(col, justify="right")
    table.add_column("Support?")
    shown = peaks[:top]
    if best and best not in shown:
        shown.append(best)
    for k in shown:
        note = "[green]support[/green]" if k is best else (k.problem or "weaker than support")
        table.add_row(f"{k.price:.2f}", f"{k.strength:.1%}", f"{k.distance:+.1%}", note)
    console.print(table)
    if best is None:
        console.print("[yellow]No support qualifies this week.[/yellow]")


def _print_histogram(snaps: ChipSnapshots, week: int, close: float, best: Peak | None) -> None:
    """The week's chip distribution, highest price first."""
    edges, mass = rebin(snaps.grid, snaps.mass[week], 25)
    if not len(mass):
        return
    table = Table(title="Chip distribution", box=None)
    table.add_column("Price", justify="right")
    table.add_column("Share", justify="right")
    table.add_column("")
    total, biggest = snaps.mass[week].sum(dtype="float64"), mass.max()
    for i in reversed(range(len(mass))):
        lo, hi = edges[i], edges[i + 1]
        marks = [
            label
            for label, price in (("close", close), ("support", best.price if best else None))
            if price is not None and lo <= price < hi
        ]
        bar = "█" * round(40 * mass[i] / biggest)
        note = f" [green]<- {', '.join(marks)}[/green]" if marks else ""
        table.add_row(f"{lo:.2f} - {hi:.2f}", f"{mass[i] / total:.1%}", bar + note)
    console.print(table)


def _print_support_history(weeks: pd.DataFrame, ma_tol: float) -> None:
    table = Table(title="Support by week", box=None)  # no borders: fits an 80-column terminal
    table.add_column("Week ending", no_wrap=True)
    for col in ("Close", "Support", "Strength", "MA5", "MA10", "MA20", "MA match", "Trend"):
        table.add_column(col, justify="right")
    for d, row in weeks.iterrows():
        mas = {c.upper(): row[c] for c in ("ma5", "ma10", "ma20")}
        gaps = {name: abs(v / row["support"] - 1) for name, v in mas.items()}
        near = {name: g for name, g in gaps.items() if g <= ma_tol}  # NaN never matches
        table.add_row(
            str(d.date()),
            *("-" if pd.isna(v) else f"{v:.2f}" for v in (row["close"], row["support"])),
            "-" if pd.isna(row["strength"]) else f"{row['strength']:.1%}",
            *("-" if pd.isna(v) else f"{v:.2f}" for v in mas.values()),
            min(near, key=near.__getitem__) if near else "-",
            "[green]up[/green]" if row["ma5"] > row["ma10"] > row["ma20"] else "-",
        )
    console.print(table)
