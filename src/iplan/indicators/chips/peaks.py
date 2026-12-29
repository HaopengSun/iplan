"""Find price clusters in a chip distribution and pick the support level.

Shared by every chip model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import Field
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks as scipy_find_peaks

from iplan.indicators.base import IndicatorParams
from iplan.indicators.chips.grid import PriceGrid
from iplan.indicators.chips.types import ChipSnapshots

_PAD = 5  # empty buckets on both sides, so a peak at the edge of the range is found too
_TAIL = 0.001  # share of chips ignored at each end when choosing the zoom


class PeakParams(IndicatorParams):
    bins: int = Field(100, ge=10)  # buckets across the week's own chip range
    smooth: float = Field(1.0, ge=0)  # Gaussian sigma, in those buckets
    prominence: float = Field(0.10, gt=0, le=1)  # relative to the tallest peak
    band: float = Field(0.03, gt=0, lt=1)  # chips within +/- this belong to a peak
    max_dist: float = Field(0.15, gt=0, lt=1)  # support is at most this far below the close
    min_strength: float = Field(0.08, ge=0, le=1)  # smallest share of all chips


@dataclass(frozen=True)
class Peak:
    price: float  # volume-weighted price of the band, not a bucket edge
    strength: float  # share of all chips inside the band
    distance: float  # price / close - 1
    problem: str | None  # why it can't be support; None when it can


def rebin(grid: PriceGrid, mass: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Zoom in on the prices that hold chips, in at most `bins` equal-percentage buckets.

    Returns (edges, mass). A fine bucket that straddles an edge is divided between
    both sides; assigning it whole would create false peaks. Never finer than the grid.

    The outermost 0.1% of chips at each end don't count when choosing the range: in
    model B old chips never reach exactly zero, and would stretch it over all history.
    """
    running = np.cumsum(mass, dtype="float64")
    if not len(running) or running[-1] <= 0:
        return np.empty(0), np.empty(0)
    lo = int(np.searchsorted(running, _TAIL * running[-1], side="right"))
    hi = int(np.searchsorted(running, (1 - _TAIL) * running[-1])) + 1
    fine_edges = grid.log_edges[lo : hi + 1]
    below = np.concatenate([[0.0], np.cumsum(mass[lo:hi], dtype="float64")])
    edges = np.linspace(fine_edges[0], fine_edges[-1], min(bins, hi - lo) + 1)
    return np.exp(edges), np.diff(np.interp(edges, fine_edges, below))


def find_peaks(
    grid: PriceGrid, mass: np.ndarray, close: float, params: PeakParams | None = None
) -> list[Peak]:
    """Every price cluster in one snapshot, strongest first."""
    p = params or PeakParams()
    edges, coarse = rebin(grid, mass, p.bins)
    if not len(coarse):
        return []
    smooth = gaussian_filter1d(np.pad(coarse, _PAD), p.smooth, mode="constant")
    at, _ = scipy_find_peaks(smooth, prominence=p.prominence * smooth.max())
    at = np.clip(at - _PAD, 0, len(coarse) - 1)

    centres = grid.centres
    total = float(mass.sum(dtype="float64"))
    peaks = []
    for middle in np.sqrt(edges[at] * edges[at + 1]):
        lo, hi = np.searchsorted(centres, [middle * (1 - p.band), middle * (1 + p.band)])
        inside = mass[lo:hi].astype("float64")
        weight = inside.sum()
        if weight <= 0:
            continue
        price = float((inside * centres[lo:hi]).sum() / weight)
        strength = float(weight / total)
        problem = None
        if price >= close:
            problem = "above close"
        elif price < close * (1 - p.max_dist):
            problem = "too far below"
        elif strength < p.min_strength:
            problem = "too weak"
        peaks.append(Peak(price, strength, price / close - 1, problem))
    return sorted(peaks, key=lambda k: (-k.strength, abs(k.distance)))


def pick_support(peaks: list[Peak]) -> Peak | None:
    """The strongest qualifying peak; on a tie, the one closer to the close."""
    return next((k for k in peaks if k.problem is None), None)


def supports(
    snaps: ChipSnapshots, close: pd.Series, params: PeakParams | None = None
) -> pd.DataFrame:
    """Support price and strength for every week; NaN when a week has none."""
    if not close.index.equals(snaps.week_ends):
        raise ValueError("weekly closes and chip snapshots cover different weeks")
    rows = np.full((len(close), 2), np.nan)
    for i, c in enumerate(close.to_numpy(dtype="float64")):
        best = pick_support(find_peaks(snaps.grid, snaps.mass[i], c, params))
        if best:
            rows[i] = best.price, best.strength
    out = pd.DataFrame(rows, columns=["support", "strength"], index=close.index)
    out["warm"] = snaps.warm
    return out


def average_cost(grid: PriceGrid, mass: np.ndarray) -> float:
    """Average price of all chips (Tonghuashun's 平均成本)."""
    total = mass.sum(dtype="float64")
    return float((mass * grid.centres).sum() / total) if total > 0 else float("nan")


def profit_ratio(grid: PriceGrid, mass: np.ndarray, close: float) -> float:
    """Share of chips bought below the close (Tonghuashun's 获利比例)."""
    total = mass.sum(dtype="float64")
    if total <= 0:
        return float("nan")
    below = np.concatenate([[0.0], np.cumsum(mass, dtype="float64")])
    return float(np.interp(np.log(close), grid.log_edges, below) / total)
