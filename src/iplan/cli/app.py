"""The `iplan` command: test, plan, data and config groups."""

from __future__ import annotations

from pathlib import Path

import typer

from iplan import __version__
from iplan.cli import config as config_cmd
from iplan.cli import data as data_cmd
from iplan.cli import plan as plan_cmd
from iplan.cli import test as test_cmd
from iplan.cli.common import AppState, console, err_console
from iplan.core.errors import IplanError
from iplan.core.logging import setup_logging
from iplan.settings import load_settings

app = typer.Typer(
    name="iplan",
    help="Investment Plan: test trading strategies on history and plan real trades.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
app.add_typer(test_cmd.app, name="test", help="Does a strategy work? (backtest, sweep, portfolio)")
app.add_typer(plan_cmd.app, name="plan", help="What do I do now? (scan, holdings)")
app.add_typer(data_cmd.app, name="data", help="Download, cache and inspect market data.")
app.add_typer(config_cmd.app, name="config", help="Show the settings a run will use.")


def _version(value: bool) -> None:
    if value:
        console.print(f"iplan {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    ctx: typer.Context,
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show debug messages."),
    config_dir: Path | None = typer.Option(
        None, "--config-dir", help="Folder with default.yaml (default: ./configs)."
    ),
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show the version and exit."
    ),
) -> None:
    try:
        settings = load_settings(config_dir)
    except IplanError as e:
        err_console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(e.exit_code) from e
    setup_logging(settings.logs_dir, verbose)
    ctx.obj = AppState(settings=settings, verbose=verbose)
