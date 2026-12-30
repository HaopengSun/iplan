"""The strategy contract: when to buy, how to buy and when to sell.

A strategy only decides. The engine asks it once per week, with the data known that
week, and carries the decisions out.
"""

from __future__ import annotations

from typing import Any, ClassVar, Protocol

from iplan.core.errors import ConfigError
from iplan.engine.context import Context
from iplan.engine.entries import Entry
from iplan.engine.exits import Exit
from iplan.engine.types import Setup
from iplan.indicators.base import IndicatorParams, IndicatorSpec


class StrategyParams(IndicatorParams):
    """Base for a strategy's settings: unknown names are an error, values can't change."""


class Strategy(Protocol):
    name: ClassVar[str]
    Params: ClassVar[type[StrategyParams]]

    def versions(self, p: Any) -> dict[str, Any]:
        """The settings to test side by side, by label. Usually just {"": p}."""
        ...

    def indicators(self, p: Any) -> list[IndicatorSpec]:
        """What to calculate before the first week. Each indicator name at most once."""
        ...

    def setup(self, ctx: Context, p: Any) -> Setup | None:
        """When to buy: a buy idea at this weekly close, or None."""
        ...

    def entries(self, p: Any) -> list[Entry]:
        """How to buy: the entry rules to test."""
        ...

    def exits(self, p: Any) -> list[Exit]:
        """When to sell: the exit rules to test."""
        ...


_REGISTRY: dict[str, Strategy] = {}


def register(cls: type) -> type:
    """Class decorator that makes a strategy available by name (--strategy)."""
    _REGISTRY[cls.name] = cls()
    return cls


def get(name: str) -> Strategy:
    if name not in _REGISTRY:
        raise ConfigError(f"Unknown strategy: {name} (available: {', '.join(names())})")
    return _REGISTRY[name]


def names() -> list[str]:
    return sorted(_REGISTRY)
