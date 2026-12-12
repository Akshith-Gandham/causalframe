"""Counterfactual canary: perturb data after a cut and look for changes at or before it.

The method (perturb the future, compare the past) is known; see docs/PRIOR_ART.md.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

Strategy = Callable[[pd.DataFrame], Any]
Array = npt.NDArray[np.float64]

DEFAULT_PROBES: tuple[str, ...] = ("nan", "shock", "permute", "gap")
GAP_WIDTH = 3
SHOCK_SCALE = 1e3
SHOCK_SHIFT = 1e9


@dataclass(frozen=True)
class Leak:
    """One detected dependence of an earlier output row on later input rows."""

    probe: str
    cut: int
    earliest_row: int
    lead: int | None


@dataclass
class CanaryReport:
    """Result of an audit. `leaked` is True if any probe changed rows at or before its cut."""

    leaked: bool
    leaks: list[Leak] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    nondeterministic: bool = False
    calls: int = 0
    seconds: float = 0.0

    @property
    def earliest_row(self) -> int | None:
        return min((x.earliest_row for x in self.leaks), default=None)


def _numeric_cols(data: pd.DataFrame) -> list[int]:
    return [i for i, dt in enumerate(data.dtypes) if pd.api.types.is_numeric_dtype(dt)]


def perturb(data: pd.DataFrame, start: int, probe: str, rng: np.random.Generator) -> pd.DataFrame:
    """Return a copy of `data` with rows `start:` altered by `probe`."""
    out = data.copy()
    cols = _numeric_cols(out)
    if start >= len(out) or not cols:
        return out
    block = out.iloc[start:, cols].to_numpy(dtype=float, copy=True)
    if probe == "nan":
        block[:] = np.nan
    elif probe == "shock":
        block = block * SHOCK_SCALE + SHOCK_SHIFT
    elif probe == "permute":
        block = block[rng.permutation(len(block))]
    else:
        raise ValueError(f"unknown probe {probe!r}")
    out.iloc[start:, cols] = block
    return out


def blank_block(data: pd.DataFrame, cut: int, width: int = GAP_WIDTH) -> pd.DataFrame:
    """Return a copy with the `width` rows ending at `cut` set to NaN (numeric columns)."""
    out = data.copy()
    cols = _numeric_cols(out)
    out.iloc[max(0, cut - width + 1) : cut + 1, cols] = np.nan
    return out


def _as_array(out: Any, n: int) -> Array:
    arr = np.asarray(out, dtype=float)
    if arr.ndim == 0 or arr.shape[0] != n:
        raise ValueError(f"output must have {n} rows, got shape {arr.shape}")
    return arr.reshape(n, -1)


def _changed_rows(a: Array, b: Array, rtol: float, atol: float) -> npt.NDArray[np.bool_]:
    if a.shape != b.shape:
        out = np.zeros(len(a), dtype=bool)
        out[0] = True
        return out
    same = np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
    return np.asarray(~same.all(axis=1))


def _lead(
    fn: Strategy,
    data: pd.DataFrame,
    base: Array,
    row: int,
    probe: str,
    seed: int,
    rtol: float,
    atol: float,
) -> tuple[int | None, int]:
    """Largest j such that perturbing rows >= row+j still changes output[row]."""
    n = len(data)
    calls = 0

    def changed(j: int) -> bool:
        nonlocal calls
        calls += 1
        pert = perturb(data, row + j, probe, np.random.default_rng(seed))
        out = _as_array(fn(pert), n)
        return bool(_changed_rows(base[row : row + 1], out[row : row + 1], rtol, atol)[0])

    if row + 1 >= n or not changed(1):
        return None, calls
    lo, hi = 1, n - 1 - row
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if changed(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo, calls


def audit(
    fn: Strategy,
    data: pd.DataFrame,
    *,
    probes: Sequence[str] = DEFAULT_PROBES,
    k: int = 8,
    seed: int = 0,
    rtol: float = 1e-9,
    atol: float = 1e-12,
    warmup_frac: float = 0.2,
    localize: bool = True,
) -> CanaryReport:
    """Audit `fn` for look-ahead. Output rows <= cut must not change when rows > cut do."""
    t0 = time.perf_counter()
    n = len(data)
    rep = CanaryReport(leaked=False)
    rng = np.random.default_rng(seed)
    try:
        base = _as_array(fn(data), n)
        again = _as_array(fn(data), n)
        rep.calls += 2
    except Exception as exc:  # noqa: BLE001
        rep.errors.append(f"baseline: {type(exc).__name__}: {exc}")
        rep.seconds = time.perf_counter() - t0
        return rep
    if _changed_rows(base, again, rtol, atol).any():
        rep.nondeterministic = True
        rep.seconds = time.perf_counter() - t0
        return rep

    lo = int(n * warmup_frac)
    pool = np.arange(lo, n - 1)
    cuts = np.sort(rng.choice(pool, size=min(k, len(pool)), replace=False))
    for probe in probes:
        for cut in cuts:
            c = int(cut)
            try:
                if probe == "gap":
                    masked = blank_block(data, c)
                    ref = _as_array(fn(masked), n)
                    pert = perturb(masked, c + 1, "shock", np.random.default_rng(seed + c))
                    rep.calls += 1
                else:
                    ref = base
                    pert = perturb(data, c + 1, probe, np.random.default_rng(seed + c))
                out = _as_array(fn(pert), n)
                rep.calls += 1
                rows = np.flatnonzero(_changed_rows(ref[: c + 1], out[: c + 1], rtol, atol))
            except Exception as exc:  # noqa: BLE001
                rep.errors.append(f"{probe}@{c}: {type(exc).__name__}: {exc}")
                continue
            if rows.size:
                r = int(rows[0])
                lead = None
                if localize and probe != "gap":
                    lead_probe = probe if probe != "permute" else "shock"
                    try:
                        lead, used = _lead(fn, data, base, r, lead_probe, seed, rtol, atol)
                        rep.calls += used
                    except Exception as exc:  # noqa: BLE001
                        rep.errors.append(f"lead {probe}@{c}: {type(exc).__name__}: {exc}")
                rep.leaks.append(Leak(probe, c, r, lead))
                rep.leaked = True
                break
    rep.seconds = time.perf_counter() - t0
    return rep


def audit_truncation(
    fn: Strategy,
    data: pd.DataFrame,
    *,
    k: int = 8,
    seed: int = 0,
    rtol: float = 1e-9,
    atol: float = 1e-12,
    warmup_frac: float = 0.2,
) -> CanaryReport:
    """Prefix test: `fn(data[:c+1])` must equal `fn(data)[:c+1]`. Ablation, not the default."""
    t0 = time.perf_counter()
    n = len(data)
    rep = CanaryReport(leaked=False)
    rng = np.random.default_rng(seed)
    try:
        base = _as_array(fn(data), n)
    except Exception as exc:  # noqa: BLE001
        rep.errors.append(f"baseline: {type(exc).__name__}: {exc}")
        return rep
    pool = np.arange(int(n * warmup_frac), n - 1)
    for cut in np.sort(rng.choice(pool, size=min(k, len(pool)), replace=False)):
        c = int(cut)
        try:
            out = _as_array(fn(data.iloc[: c + 1]), c + 1)
            rep.calls += 1
        except Exception as exc:  # noqa: BLE001
            rep.errors.append(f"truncate@{c}: {type(exc).__name__}: {exc}")
            continue
        rows = np.flatnonzero(_changed_rows(base[: c + 1], out, rtol, atol))
        if rows.size:
            rep.leaks.append(Leak("truncate", c, int(rows[0]), None))
            rep.leaked = True
            break
    rep.seconds = time.perf_counter() - t0
    return rep
