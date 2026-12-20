"""Shared CLI state and consoles (kept apart from app.py to avoid import cycles)."""

from __future__ import annotations

from dataclasses import dataclass

import typer
from rich.console import Console

from iplan.settings import Settings

console = Console()
err_console = Console(stderr=True)


@dataclass
class AppState:
    settings: Settings
    verbose: bool


def state(ctx: typer.Context) -> AppState:
    obj = ctx.find_root().obj
    if not isinstance(obj, AppState):  # pragma: no cover - only if the callback was skipped
        raise RuntimeError("iplan settings were not loaded")
    return obj


def not_built(milestone: str) -> None:
    console.print(f"[yellow]Not built yet:[/yellow] this arrives in {milestone}.")
