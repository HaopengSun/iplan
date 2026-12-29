"""Indicator results on disk, one .npz per ticker, indicator and parameter set.

The file name holds the last date and a fingerprint of the input data. The date
alone is not enough: a split refetch rescales every old price but keeps the date.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from iplan.core.io import write_atomic
from iplan.indicators.base import Bars, Indicator

log = logging.getLogger(__name__)


class IndicatorCache:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)

    def _prefix(self, indicator: Indicator, key: str, bars: Bars) -> str:
        return f"{bars.ticker}_{indicator.name}_{key}_"

    def path(self, indicator: Indicator, key: str, bars: Bars) -> Path:
        last = f"{bars.daily.index[-1]:%Y%m%d}" if len(bars.daily) else "empty"
        data = bars.fingerprint_with_shares if indicator.uses_shares else bars.fingerprint
        return self.folder / f"{self._prefix(indicator, key, bars)}{last}_{data}.npz"

    def load(self, indicator: Indicator, key: str, bars: Bars) -> Any | None:
        """The stored result, or None when there is none or it can't be read."""
        path = self.path(indicator, key, bars)
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as f:
                return indicator.from_arrays({k: f[k] for k in f.files})
        except Exception as e:  # any damaged file: it is rebuilt from prices
            log.warning("%s: unreadable indicator cache %s (%s), recomputing", bars.ticker, path, e)
            return None

    def save(self, indicator: Indicator, key: str, bars: Bars, result: Any) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.path(indicator, key, bars)
        arrays = indicator.to_arrays(result)

        def write(tmp: Path) -> None:
            with tmp.open("wb") as f:  # a handle, so numpy doesn't append ".npz" to the name
                np.savez_compressed(f, **arrays)

        write_atomic(path, write)
        for old in self.folder.glob(f"{self._prefix(indicator, key, bars)}*.npz"):
            if old != path:
                old.unlink(missing_ok=True)
