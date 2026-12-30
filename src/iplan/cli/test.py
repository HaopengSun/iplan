"""`iplan test ...`: backtest, sweep, portfolio, compare (M4 onwards)."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.table import Table

from iplan.cli.common import console, err_console, not_built, state
from iplan.cli.data import make_market_data
from iplan.core import clock
from iplan.core.errors import ConfigError, IplanError
from iplan.workflows.test.backtest import (
    BacktestRequest,
    BacktestResult,
    run_backtest,
    write_trades,
)

log = logging.getLogger(__name__)
app = typer.Typer(no_args_is_help=True)


@app.command()
def backtest(
    ctx: typer.Context,
    tickers: list[str] = typer.Argument(..., help="Tickers in the cache."),
    strategy: str = typer.Option("chip_support", help="Which strategy to test."),
    entry: str | None = typer.Option(None, help="Only this entry rule: touch or confirm."),
    exit_: str | None = typer.Option(
        None, "--exit", help="Only this exit rule: hold_trend, sell_strength, 2r or time26."
    ),
    start: datetime | None = typer.Option(
        None, formats=["%Y-%m-%d"], help="First week that may have a setup (default: 15 years ago)."
    ),
    end: datetime | None = typer.Option(None, formats=["%Y-%m-%d"], help="Last day to use."),
    cost_bps: float = typer.Option(10.0, help="Cost per buy and per sale; 10 = 0.10%."),
    param: list[str] = typer.Option(
        [], "--param", help="A strategy setting as name=value, e.g. model=A. Can be repeated."
    ),
    out: Path | None = typer.Option(None, help="Trade log file (default: in the reports folder)."),
) -> None:
    """Backtest a strategy on one or more tickers and write a trade log (CSV)."""
    settings = state(ctx).settings
    md = make_market_data(settings)
    results: list[BacktestResult] = []
    failed: list[IplanError] = []
    try:
        params = _parse_params(param)
        for ticker in tickers:
            request = BacktestRequest(
                ticker=ticker,
                strategy=strategy,
                params=params,
                entry=entry,
                exit=exit_,
                start=start.date() if start else None,
                end=end.date() if end else None,
                cost_bps=cost_bps,
            )
            try:
                results.append(run_backtest(request, settings, md))
            except ConfigError:
                raise  # wrong for every ticker
            except IplanError as e:
                log.error("%s", e)
                failed.append(e)
    except ConfigError as e:
        err_console.print(f"[red]{e}[/red]")
        raise typer.Exit(e.exit_code) from e

    for result in results:
        _print_result(result)
    for e in failed:
        err_console.print(f"[red]Failed:[/red] {e}")
    if results:
        name = "_".join([strategy, *(r.ticker for r in results)][:4])
        path = out or settings.reports.out_dir / f"trades_{name}_{clock.today_et()}.csv"
        count = write_trades(results, path)
        console.print(f"{count} trades written to {path}" if count else "No trades.")
        console.print(
            "These results are not compared with random buying yet (M6), "
            "so they don't show whether the strategy has an edge."
        )
    if failed:
        raise typer.Exit(1 if results else failed[0].exit_code)


def _parse_params(items: list[str]) -> dict[str, Any]:
    """["stop=0.05", "mas=10,20"] -> {"stop": 0.05, "mas": [10, 20]}"""
    out: dict[str, Any] = {}
    for item in items:
        name, sign, text = item.partition("=")
        if not sign or not name.strip() or not text.strip():
            raise ConfigError(f"--param needs name=value, not {item!r}")
        try:
            out[name.strip()] = yaml.safe_load(f"[{text}]" if "," in text else text)
        except yaml.YAMLError as e:
            raise ConfigError(f"--param {name}: can't read the value {text!r}") from e
    return out


def _print_result(result: BacktestResult) -> None:
    table = Table(title=f"{result.ticker} {result.strategy}, {result.start} to {result.end}")
    table.add_column("Variant", no_wrap=True)
    for col in ("Orders", "Filled", "Trades", "Won", "Avg R", "Avg %"):
        table.add_column(col, justify="right")
    for v in result.variants:
        done = [t for t in v.trades if not t.open_at_end]
        n = len(done)
        table.add_row(
            " ".join(x for x in (v.version, v.entry, v.exit) if x),
            str(v.orders["placed"]),
            str(v.orders["filled"]),
            f"{n}" + ("+1" if len(v.trades) > n else ""),
            f"{sum(t.pct_return > 0 for t in done) / n:.0%}" if n else "-",
            f"{sum(t.r_multiple for t in done) / n:+.2f}" if n else "-",
            f"{sum(t.pct_return for t in done) / n:+.1%}" if n else "-",
        )
    console.print(table)
    if any(t.open_at_end for v in result.variants for t in v.trades):
        console.print("+1: a trade still open at the end; not counted in the results.")
    for warning in result.warnings:
        console.print(f"[yellow]{result.ticker}:[/yellow] {warning}")


@app.command()
def sweep() -> None:
    """Find settings that work on older data, then check them on recent data."""
    not_built("M7")


@app.command()
def portfolio() -> None:
    """Replay a variant on the whole watchlist with capital and sizing."""
    not_built("M8")


@app.command()
def compare() -> None:
    """Compare two stored runs side by side."""
    not_built("M11")
