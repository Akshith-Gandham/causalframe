import numpy as np
import pandas as pd

from benchmarks.mutants.helpers import merge_fwd, mom, xrank
from benchmarks.registry import case


@case("E01", "E", "dev")
def e01(px):
    slow = mom(px, 20).rolling(5).mean().iloc[::5]
    m = merge_fwd(px.iloc[:, :2], slow.iloc[:, :2].add_suffix("_s"))
    return m.filter(like="_s")


@case("E02", "E", "dev")
def e02(px):
    r = px.pct_change(fill_method=None)
    return r.groupby(px.index.to_period("M")).transform("mean")


@case("E03", "E", "dev")
def e03(px):
    w = px.resample("W").last()
    w.index = w.index - pd.Timedelta(days=6)
    return w.reindex(px.index, method="ffill").pct_change(5, fill_method=None)


@case("E04", "E", "test")
def e04(px):
    left = px.iloc[:, :3].reset_index().rename(columns={"index": "t"})
    ev = px.iloc[::7, 3:5].shift(-1).reset_index().rename(columns={"index": "t"}).dropna()
    m = pd.merge_asof(left, ev, on="t", direction="forward", suffixes=("", "_e"))
    return m.drop(columns="t").to_numpy()


@case("E05", "E", "test")
def e05(px):
    w = px.resample("W").last()
    return w.reindex(px.index, method="bfill").pct_change(5, fill_method=None)


@case("E06", "E", "test")
def e06(px):
    r = px.pct_change(fill_method=None)
    return xrank(r.groupby(px.index.to_period("W")).transform("sum"))


@case("E07", "E", "test")
def e07(px):
    w = px.resample("W").last().pct_change(fill_method=None)
    w.index = w.index.to_period("W").start_time
    return w.reindex(px.index, method="ffill")


@case("E08", "E", "test")
def e08(px):
    m = px.resample("ME").mean()
    m.index = m.index.to_period("M").start_time
    return (px / m.reindex(px.index, method="ffill") - 1)


@case("E09", "E", "test")
def e09(px):
    s = px.iloc[::5].reindex(px.index).interpolate(limit_area="inside")
    return s.pct_change(5, fill_method=None)


@case("E10", "E", "test")
def e10(px):
    w = px.resample("W").last()
    return w.reindex(px.index, method="nearest").pct_change(3, fill_method=None)
