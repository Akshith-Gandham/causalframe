"""Runtime causal taint: every cell carries the latest source row that contributed to it.

`CausalFrame` wraps a DataFrame or Series next to a same-shaped `tau` object. Source cell (i, j)
starts with tau = i. Each supported operation propagates tau with its causal rule. At the end an
output cell leaks if tau is later than the time of its own row label. Unsupported operations raise
`TaintGap` instead of silently dropping taint. This is a debug mode, not a proof of causality.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

import numpy as np
import pandas as pd

NEG = -np.inf
npt_arr = np.ndarray[Any, np.dtype[np.float64]]


class TaintGap(Exception):
    """Raised when code uses an operation whose taint rule is not implemented."""


class _Ctx:
    index: pd.Index | None = None
    trace: bool = False
    sites: ClassVar[list[tuple[str, int, str]]] = []


def _row_time(labels: pd.Index) -> npt_arr:
    base = _Ctx.index
    assert base is not None
    pos = base.get_indexer(labels)
    miss = pos < 0
    if miss.any():
        pos = pos.astype(float)
        pos[miss] = base.searchsorted(labels[miss], side="right") - 1
    return np.asarray(pos, dtype=float)


def _tmax(a: Any, b: Any) -> Any:
    """Elementwise max of two tau objects with pandas alignment and broadcasting."""
    if np.isscalar(a) or np.isscalar(b):
        return np.maximum(a, b)
    if isinstance(a, pd.DataFrame) and isinstance(b, pd.Series):
        b = _spread(b, a)
    elif isinstance(b, pd.DataFrame) and isinstance(a, pd.Series):
        a = _spread(a, b)
    a2, b2 = a.align(b, join="outer", fill_value=NEG)
    return np.maximum(a2, b2)


def _spread(s: pd.Series, like: pd.DataFrame) -> pd.DataFrame:
    if s.index.equals(like.columns) or set(s.index) <= set(like.columns):
        row = s.reindex(like.columns).to_numpy()
        return pd.DataFrame(np.tile(row, (len(like), 1)), index=like.index, columns=like.columns)
    col = s.reindex(like.index).to_numpy()
    return pd.DataFrame(np.tile(col[:, None], (1, like.shape[1])), index=like.index, columns=like.columns)


def _wrap(v: Any, t: Any) -> CausalFrame:
    if isinstance(v, pd.DataFrame | pd.Series) or np.isscalar(v):
        return CausalFrame(v, t)
    raise TaintGap(f"cannot wrap {type(v).__name__}")


def _parts(x: Any) -> tuple[Any, Any]:
    if isinstance(x, CausalFrame):
        return x.v, x.t
    if isinstance(x, pd.DataFrame | pd.Series | np.ndarray) or np.isscalar(x) or x is None:
        return x, NEG
    raise TaintGap(f"unsupported operand {type(x).__name__}")


def _site() -> tuple[str, int, str]:
    for fr in inspect.stack()[3:]:
        if "causalframe" not in fr.filename.replace("\\", "/").split("/src/")[-1][:20]:
            return (fr.filename, fr.lineno, (fr.code_context or [""])[0].strip())
    return ("?", 0, "")


class CausalFrame:
    """Value object (`v`) plus its taint object (`t`), DataFrame or Series shaped alike."""

    __array_priority__ = 1000

    def __init__(self, v: Any, t: Any) -> None:
        self.v = v
        self.t = t
        self.sel: float = NEG
        if _Ctx.trace:
            self._check()

    def _check(self) -> None:
        if isinstance(self.t, pd.DataFrame | pd.Series):
            lim = _row_time(self.t.index)
            tt = self.t.to_numpy(dtype=float)
            lim2 = lim[:, None] if tt.ndim == 2 else lim
            if (tt > lim2).any():
                _Ctx.sites.append(_site())

    def _bin(self, other: Any, fn: Callable[[Any, Any], Any], rev: bool = False) -> CausalFrame:
        ov, ot = _parts(other)
        v = fn(ov, self.v) if rev else fn(self.v, ov)
        return _wrap(v, _tmax(self.t, ot))

    def __add__(self, o: Any) -> CausalFrame:
        return self._bin(o, lambda a, b: a + b)

    def __radd__(self, o: Any) -> CausalFrame:
        return self._bin(o, lambda a, b: a + b, True)

    def __sub__(self, o: Any) -> CausalFrame:
        return self._bin(o, lambda a, b: a - b)

    def __rsub__(self, o: Any) -> CausalFrame:
        return self._bin(o, lambda a, b: a - b, True)

    def __mul__(self, o: Any) -> CausalFrame:
        return self._bin(o, lambda a, b: a * b)

    def __rmul__(self, o: Any) -> CausalFrame:
        return self._bin(o, lambda a, b: a * b, True)

    def __truediv__(self, o: Any) -> CausalFrame:
        return self._bin(o, lambda a, b: a / b)

    def __rtruediv__(self, o: Any) -> CausalFrame:
        return self._bin(o, lambda a, b: a / b, True)

    def __pow__(self, o: Any) -> CausalFrame:
        return self._bin(o, lambda a, b: a**b)

    def __gt__(self, o: Any) -> CausalFrame:
        return self._bin(o, lambda a, b: a > b)

    def __lt__(self, o: Any) -> CausalFrame:
        return self._bin(o, lambda a, b: a < b)

    def __ge__(self, o: Any) -> CausalFrame:
        return self._bin(o, lambda a, b: a >= b)

    def __le__(self, o: Any) -> CausalFrame:
        return self._bin(o, lambda a, b: a <= b)

    def __and__(self, o: Any) -> CausalFrame:
        return self._bin(o, lambda a, b: a & b)

    def __or__(self, o: Any) -> CausalFrame:
        return self._bin(o, lambda a, b: a | b)

    def __neg__(self) -> CausalFrame:
        return _wrap(-self.v, self.t)

    def __invert__(self) -> CausalFrame:
        return _wrap(~self.v, self.t)

    def __abs__(self) -> CausalFrame:
        return _wrap(abs(self.v), self.t)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kw: Any) -> Any:
        if method != "__call__" or kw.get("out") is not None:
            raise TaintGap(f"ufunc method {ufunc.__name__}.{method}")
        parts = [_parts(x) for x in inputs]
        t: Any = NEG
        for _, pt in parts:
            t = _tmax(t, pt) if not np.isscalar(t) else pt if not np.isscalar(pt) else np.maximum(t, pt)
        return _wrap(ufunc(*[p[0] for p in parts], **kw), t)

    def __array__(self, *a: Any, **k: Any) -> Any:
        raise TaintGap("converting to a plain array drops taint; use .numpy()")

    def numpy(self) -> CausalArray:
        """Explicit taint-carrying numpy view."""
        return CausalArray(np.asarray(self.v.to_numpy(dtype=float)), np.asarray(self.t.to_numpy(dtype=float)))

    @property
    def index(self) -> pd.Index:
        if self.sel > NEG:
            raise TaintGap("labels of a selection made by tainted values would drop taint")
        return self.v.index  # type: ignore[no-any-return]

    @property
    def columns(self) -> pd.Index:
        if self.sel > NEG:
            raise TaintGap("labels of a selection made by tainted values would drop taint")
        return self.v.columns  # type: ignore[no-any-return]

    @property
    def shape(self) -> tuple[int, ...]:
        return self.v.shape  # type: ignore[no-any-return]

    def __len__(self) -> int:
        return len(self.v)

    @property
    def iloc(self) -> _Indexer:
        return _Indexer(self, "iloc")

    @property
    def loc(self) -> _Indexer:
        return _Indexer(self, "loc")

    def __getitem__(self, key: Any) -> CausalFrame:
        if isinstance(key, slice | str | list | pd.Index):
            return _wrap(self.v[key], self.t[key])
        kv, kt = _parts(key)
        if isinstance(key, CausalFrame):
            out = _wrap(self.v[kv], _tmax(self.t[kv], kt.max() if hasattr(kt, "max") else kt))
            out.sel = float(np.max(kt.to_numpy())) if hasattr(kt, "to_numpy") else float(kt)
            return out
        return _wrap(self.v[kv], self.t[kv])

    def _same(self, name: str, *a: Any, **k: Any) -> CausalFrame:
        return _wrap(getattr(self.v, name)(*a, **k), self.t)

    def _tau_apply(self, name: str, *a: Any, **k: Any) -> Any:
        return getattr(self.t, name)(*a, **k)

    def shift(self, periods: int = 1, freq: Any = None, **k: Any) -> CausalFrame:
        return _wrap(self.v.shift(periods, freq=freq, **k), self.t.shift(periods, freq=freq, **k).fillna(NEG))

    def diff(self, periods: int = 1) -> CausalFrame:
        return _wrap(self.v.diff(periods), _tmax(self.t, self.t.shift(periods).fillna(NEG)))

    def pct_change(self, periods: int = 1, **k: Any) -> CausalFrame:
        return _wrap(self.v.pct_change(periods, **k), _tmax(self.t, self.t.shift(periods).fillna(NEG)))

    def _method_bin(self, name: str, other: Any, **k: Any) -> CausalFrame:
        ov, ot = _parts(other)
        return _wrap(getattr(self.v, name)(ov, **k), _tmax(self.t, ot))

    def add(self, other: Any, **k: Any) -> CausalFrame:
        return self._method_bin("add", other, **k)

    def sub(self, other: Any, **k: Any) -> CausalFrame:
        return self._method_bin("sub", other, **k)

    def mul(self, other: Any, **k: Any) -> CausalFrame:
        return self._method_bin("mul", other, **k)

    def div(self, other: Any, **k: Any) -> CausalFrame:
        return self._method_bin("div", other, **k)

    def abs(self) -> CausalFrame:
        return self._same("abs")

    def round(self, *a: Any) -> CausalFrame:
        return self._same("round", *a)

    def copy(self) -> CausalFrame:
        return _wrap(self.v.copy(), self.t.copy())

    def isna(self) -> CausalFrame:
        return self._same("isna")

    def notna(self) -> CausalFrame:
        return self._same("notna")

    def astype(self, *a: Any, **k: Any) -> CausalFrame:
        return self._same("astype", *a, **k)

    def fillna(self, value: Any = None, **k: Any) -> CausalFrame:
        if k.get("method") is not None or isinstance(value, CausalFrame | pd.DataFrame | pd.Series):
            raise TaintGap("fillna with method or non-scalar value")
        return _wrap(self.v.fillna(value, **k), self.t)

    def clip(self, lower: Any = None, upper: Any = None, **k: Any) -> CausalFrame:
        lv, lt = _parts(lower)
        uv, ut = _parts(upper)
        t = self.t
        for pt in (lt, ut):
            if not np.isscalar(pt):
                t = _tmax(t, pt)
        return _wrap(self.v.clip(lv, uv, **k), t)

    def where(self, cond: Any, other: Any = np.nan, **k: Any) -> CausalFrame:
        cv, ct = _parts(cond)
        ov, ot = _parts(other)
        t = _tmax(_tmax(self.t, ct), ot)
        return _wrap(self.v.where(cv, ov, **k), t)

    def mask(self, cond: Any, other: Any = np.nan, **k: Any) -> CausalFrame:
        cv, ct = _parts(cond)
        ov, ot = _parts(other)
        return _wrap(self.v.mask(cv, ov, **k), _tmax(_tmax(self.t, ct), ot))

    def _fill(self, name: str) -> CausalFrame:
        ok = self.v.notna()
        t2 = getattr(self.t.where(ok), name)()
        v = getattr(self.v, name)()
        return _wrap(v, t2.where(v.notna(), NEG))

    def ffill(self) -> CausalFrame:
        return self._fill("ffill")

    def bfill(self) -> CausalFrame:
        return self._fill("bfill")

    def cumsum(self) -> CausalFrame:
        return _wrap(self.v.cumsum(), self.t.cummax())

    cumprod = cummax = cummin = cumsum

    def _red(self, name: str, *a: Any, **k: Any) -> CausalFrame:
        axis = k.get("axis", 0)
        v = getattr(self.v, name)(*a, **k)
        if isinstance(self.v, pd.Series):
            return _wrap(v, self.t.max())
        return _wrap(v, self.t.max(axis=1 if axis in (1, "columns") else 0))

    def mean(self, *a: Any, **k: Any) -> CausalFrame:
        return self._red("mean", *a, **k)

    std = var = sum = min = max = median = quantile = prod = count = mean

    def rank(self, axis: int = 0, **k: Any) -> CausalFrame:
        v = self.v.rank(axis=axis, **k)
        if isinstance(self.v, pd.Series):
            return _wrap(v, self.t.max())
        if axis == 1:
            rt = self.t.max(axis=1)
            t = pd.DataFrame(np.tile(rt.to_numpy()[:, None], (1, self.v.shape[1])), index=v.index, columns=v.columns)
        else:
            ct = self.t.max(axis=0)
            t = pd.DataFrame(np.tile(ct.to_numpy()[None, :], (len(v), 1)), index=v.index, columns=v.columns)
        return _wrap(v, t)

    def rolling(self, window: int, min_periods: int | None = None, center: bool = False, **k: Any) -> _Window:
        if k:
            raise TaintGap(f"rolling options {sorted(k)}")
        return _Window(self, "rolling", {"window": window, "min_periods": min_periods, "center": center})

    def expanding(self, min_periods: int = 1) -> _Window:
        return _Window(self, "expanding", {"min_periods": min_periods})

    def ewm(self, **k: Any) -> _Window:
        return _Window(self, "ewm", k)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        raise TaintGap(f"no taint rule for .{name}")


class _Indexer:
    def __init__(self, cf: CausalFrame, kind: str) -> None:
        self.cf, self.kind = cf, kind

    def __getitem__(self, key: Any) -> CausalFrame:
        if isinstance(key, CausalFrame):
            raise TaintGap("indexing by a tainted key")
        return _wrap(getattr(self.cf.v, self.kind)[key], getattr(self.cf.t, self.kind)[key])


class _Window:
    def __init__(self, cf: CausalFrame, kind: str, kw: dict[str, Any]) -> None:
        self.cf, self.kind, self.kw = cf, kind, kw

    def _t(self) -> Any:
        t = self.cf.t
        if self.kind == "rolling":
            return t.rolling(self.kw["window"], min_periods=1, center=self.kw["center"]).max()
        return t.expanding(min_periods=1).max()

    def _agg(self, name: str, *a: Any, **k: Any) -> CausalFrame:
        obj = getattr(self.cf.v, self.kind)(**self.kw)
        return _wrap(getattr(obj, name)(*a, **k), self._t())

    def mean(self, *a: Any, **k: Any) -> CausalFrame:
        return self._agg("mean", *a, **k)

    std = var = sum = min = max = median = count = mean

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        raise TaintGap(f"no taint rule for {self.kind}().{name}")


class CausalArray(np.ndarray):
    """numpy array with a parallel `tau` array. Unsupported numpy functions raise TaintGap."""

    tau: npt_arr

    def __new__(cls, a: Any, tau: Any) -> Self:
        obj = np.asarray(a, dtype=float).view(cls)
        obj.tau = np.asarray(tau, dtype=float)
        return obj

    def __array_finalize__(self, obj: Any) -> None:
        self.tau = getattr(obj, "tau", np.array(NEG))

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kw: Any) -> Any:
        if method != "__call__":
            raise TaintGap(f"ufunc method {ufunc.__name__}.{method}")
        vals = [np.asarray(x) if isinstance(x, CausalArray) else x for x in inputs]
        taus = [x.tau if isinstance(x, CausalArray) else NEG for x in inputs]
        t = taus[0]
        for x in taus[1:]:
            t = np.maximum(t, x)
        out = ufunc(*vals, **kw)
        return CausalArray(out, np.broadcast_to(t, np.shape(out)).copy())

    def __array_function__(self, func: Any, types: Any, args: Any, kwargs: Any) -> Any:
        name = func.__name__
        a = args[0]
        if name == "roll":
            shift, axis = args[1], kwargs.get("axis", args[2] if len(args) > 2 else None)
            return CausalArray(np.roll(np.asarray(a), shift, axis), np.roll(a.tau, shift, axis))
        if name in ("cumsum", "cumprod", "maximum.accumulate"):
            axis = kwargs.get("axis", 0)
            return CausalArray(func(np.asarray(a), axis=axis), np.maximum.accumulate(a.tau, axis=axis))
        if name in ("mean", "sum", "std", "var", "median", "min", "max", "nanmean", "nansum", "nanstd", "amax", "amin"):
            axis = kwargs.get("axis")
            return CausalArray(func(np.asarray(a), **kwargs), np.max(a.tau, axis=axis))
        if name == "diff":
            n = kwargs.get("n", 1)
            v = np.diff(np.asarray(a), n=n, axis=0)
            return CausalArray(v, np.maximum(a.tau[n:], a.tau[:-n]))
        if name == "concatenate":
            seq = a
            axis = kwargs.get("axis", 0)
            vals = [np.asarray(x) for x in seq]
            taus = [x.tau if isinstance(x, CausalArray) else np.full(np.shape(x), NEG) for x in seq]
            return CausalArray(np.concatenate(vals, axis=axis), np.concatenate(taus, axis=axis))
        raise TaintGap(f"no taint rule for numpy.{name}")

    def __getitem__(self, key: Any) -> CausalArray:
        out = np.asarray(self).__getitem__(key)
        return CausalArray(out, np.broadcast_to(self.tau, self.shape)[key] if self.tau.shape == self.shape else self.tau)


@dataclass
class TaintReport:
    """Outcome of a taint audit. `status` is clean, leak or gap."""

    status: str
    leak_rows: int = 0
    earliest_row: int | None = None
    max_lead: float | None = None
    gap: str | None = None
    sites: list[tuple[str, int, str]] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def leaked(self) -> bool:
        return self.status == "leak"


def audit(fn: Callable[[Any], Any], data: pd.DataFrame, *, trace: bool = False) -> TaintReport:
    """Run `fn` on a tainted copy of `data` and check the output's taint against row time."""
    t0 = time.perf_counter()
    n = len(data)
    _Ctx.index = data.index
    _Ctx.trace = trace
    _Ctx.sites = []
    tau = pd.DataFrame(np.tile(np.arange(n, dtype=float)[:, None], (1, data.shape[1])), index=data.index, columns=data.columns)
    try:
        out = fn(CausalFrame(data.copy(), tau))
        if isinstance(out, CausalArray):
            raise TaintGap("function returned a CausalArray; wrap it back with the original index")
        if not isinstance(out, CausalFrame):
            raise TaintGap(f"output is {type(out).__name__}; taint was lost on the way")
        tt = out.t
        vv = out.v
        lim = _row_time(vv.index)
        if isinstance(tt, pd.Series):
            tt, vv = tt.to_frame(), vv.to_frame()
        bad = (tt.to_numpy(dtype=float) > lim[:, None]) & vv.notna().to_numpy()
        rows = np.flatnonzero(bad.any(axis=1))
        lead = float((tt.to_numpy(dtype=float) - lim[:, None])[bad].max()) if bad.any() else None
        rep = TaintReport("leak" if rows.size else "clean", int(rows.size), int(rows[0]) if rows.size else None, lead,
                          sites=list(dict.fromkeys(_Ctx.sites)))
    except TaintGap as e:
        rep = TaintReport("gap", gap=str(e))
    except Exception as e:  # noqa: BLE001
        rep = TaintReport("gap", gap=f"{type(e).__name__}: {e}")
    finally:
        _Ctx.index = None
        _Ctx.trace = False
    rep.seconds = time.perf_counter() - t0
    return rep
