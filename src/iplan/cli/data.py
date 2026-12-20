"""`iplan data ...`: fetch, info, bars."""

from __future__ import annotations

import logging
from datetime import date, datetime

import pandas as pd
import typer
from rich.table import Table

from iplan.cli.common import console, err_console, not_built, state
from iplan.core import bars, clock, events, universe
from iplan.core.data.cache import FetchReport, MarketData
from iplan.core.data.source import DataSource
from iplan.core.data.yfinance import YFinanceSource
from iplan.core.errors import ConfigError, IplanError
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
    weekly = bars.add_mas(bars.to_weekly(daily)).tail(weeks)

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
def chips() -> None:
    """Show chip-distribution peaks for a ticker and date."""
    not_built("M2 (model A) and M3 (model B)")
