"""The indicator contract: what goes in, how one is requested, and compute()."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, TypeVar

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError

from iplan.core.bars import to_weekly
from iplan.core.data.source import PRICE_COLUMNS
from iplan.core.errors import ConfigError

if TYPE_CHECKING:
    from iplan.indicators.cache import IndicatorCache

P = TypeVar("P", bound=BaseModel)


class IndicatorParams(BaseModel):
    """Base for parameter models: unknown names are an error, values can't change."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def parse_params(model: type[P], what: str, values: dict[str, Any]) -> P:
    try:
        return model.model_validate(values)
    except ValidationError as e:
        problems = "; ".join(
            f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()
        )
        raise ConfigError(f"Invalid {what} settings: {problems}") from e


@dataclass(frozen=True)
class Bars:
    """The input every indicator gets: one ticker's daily and completed weekly bars.

    Share counts are optional; only indicators with uses_shares need them.
    """

    ticker: str
    daily: pd.DataFrame
    weekly: pd.DataFrame
    shares: pd.DataFrame | None = None

    @classmethod
    def from_daily(
        cls,
        ticker: str,
        daily: pd.DataFrame,
        now: datetime | None = None,
        shares: pd.DataFrame | None = None,
    ) -> Bars:
        return cls(ticker.upper(), daily, to_weekly(daily, now=now), shares)

    @cached_property
    def fingerprint(self) -> str:
        """Changes whenever the data does, including a split that rescales old prices.

        The week ends are included because the last week can become complete
        (a Friday holiday) without any new daily bar.
        """
        h = hashlib.sha1()
        h.update(self.daily.index.to_numpy(dtype="datetime64[ns]").tobytes())
        h.update(self.daily[PRICE_COLUMNS].to_numpy(dtype="float64").tobytes())
        h.update(self.weekly.index.to_numpy(dtype="datetime64[ns]").tobytes())
        return h.hexdigest()[:12]

    @cached_property
    def fingerprint_with_shares(self) -> str:
        """Like fingerprint, but also changes when the share counts do."""
        h = hashlib.sha1(self.fingerprint.encode())
        if self.shares is not None:
            h.update(self.shares.index.to_numpy(dtype="datetime64[ns]").tobytes())
            h.update(self.shares["shares"].to_numpy(dtype="float64").tobytes())
        return h.hexdigest()[:12]


@dataclass(frozen=True)
class IndicatorSpec:
    """A request for one indicator with some parameters; hashable, order-independent."""

    name: str
    params: tuple[tuple[str, Any], ...] = ()

    @classmethod
    def of(cls, name: str, **params: Any) -> IndicatorSpec:
        items = ((k, tuple(v) if isinstance(v, list) else v) for k, v in params.items())
        return cls(name, tuple(sorted(items)))


class Indicator(Protocol):
    name: ClassVar[str]
    version: ClassVar[int]  # raise it when the maths changes, so old cache files are ignored
    Params: ClassVar[type[IndicatorParams]]
    cacheable: ClassVar[bool]
    uses_shares: ClassVar[bool]  # its cached result depends on the share counts too

    def compute(self, bars: Bars, params: Any) -> Any: ...

    # Only called when cacheable is True.
    def to_arrays(self, result: Any) -> dict[str, np.ndarray]: ...

    def from_arrays(self, arrays: dict[str, np.ndarray]) -> Any: ...


_REGISTRY: dict[str, Indicator] = {}


def register(cls: type) -> type:
    """Class decorator that makes an indicator available to compute() by name."""
    _REGISTRY[cls.name] = cls()
    return cls


def get(name: str) -> Indicator:
    if name not in _REGISTRY:
        raise ConfigError(f"Unknown indicator: {name} (available: {', '.join(sorted(_REGISTRY))})")
    return _REGISTRY[name]


def digest(indicator: Indicator, params: BaseModel) -> str:
    """Identifies an indicator, its version and its full parameters (defaults included)."""
    text = json.dumps(
        [indicator.name, indicator.version, params.model_dump(mode="json")], sort_keys=True
    )
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def compute(
    specs: Iterable[IndicatorSpec], bars: Bars, cache: IndicatorCache | None = None
) -> dict[IndicatorSpec, Any]:
    """Compute every requested indicator, using the cache for the expensive ones."""
    out: dict[IndicatorSpec, Any] = {}
    done: dict[str, Any] = {}
    for spec in specs:
        indicator = get(spec.name)
        params = parse_params(indicator.Params, spec.name, dict(spec.params))
        key = digest(indicator, params)
        if key not in done:
            use_cache = cache if indicator.cacheable else None
            result = use_cache.load(indicator, key, bars) if use_cache else None
            if result is None:
                result = indicator.compute(bars, params)
                if use_cache:
                    use_cache.save(indicator, key, bars, result)
            done[key] = result
        out[spec] = done[key]
    return out
