"""Interval estimates: Wilson for rates, circular block bootstrap for time series."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def circular_block_bootstrap(
    x: npt.NDArray[np.float64],
    stat: Callable[[npt.NDArray[np.float64]], float],
    *,
    block: int = 10,
    b: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Return (point, lo, hi) of `stat` under a circular block bootstrap of rows of `x`."""
    n = len(x)
    rng = np.random.default_rng(seed)
    nblocks = math.ceil(n / block)
    offs = np.arange(block)
    draws = np.empty(b)
    for i in range(b):
        starts = rng.integers(0, n, nblocks)
        idx = ((starts[:, None] + offs[None, :]) % n).ravel()[:n]
        draws[i] = stat(x[idx])
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(stat(x)), float(lo), float(hi)
