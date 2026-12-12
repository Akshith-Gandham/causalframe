import numpy as np
import pandas as pd

from benchmarks.mutants.helpers import mom, xrank
from benchmarks.registry import case


@case("G01", "G", "dev")
def g01(px):
    keep = px.iloc[-1] > px.iloc[0]
    return mom(px, 20).where(keep, np.nan, axis=1)


@case("G02", "G", "dev")
def g02(px):
    s = mom(px, 20)
    return s.where(px.mean() > px.mean().median(), np.nan, axis=1)


@case("G03", "G", "test")
def g03(px):
    adj = px / px.iloc[-1]
    return adj - adj.shift(20)


@case("G04", "G", "test")
def g04(px):
    bad = px.iloc[-1].isna()
    return mom(px, 10).where(~bad, np.nan, axis=1)


@case("G05", "G", "test")
def g05(px):
    top = px.iloc[-60:].mean().nlargest(4).index
    return mom(px, 20)[top]


@case("G06", "G", "test")
def g06(px):
    vol = px.pct_change(fill_method=None).abs().mean()
    keep = vol.nsmallest(5).index
    return xrank(mom(px, 20))[keep]


@case("G07", "G", "test")
def g07(px):
    factor = np.linspace(0.5, 1.0, len(px))[::-1]
    adj = px.mul(1.0 / px.iloc[-1].to_numpy(), axis=1).mul(factor, axis=0)
    return adj.diff(10)


@case("G08", "G", "test")
def g08(px):
    miss = px.isna().sum()
    return mom(px, 20).loc[:, miss <= miss.median()]


@case("G09", "G", "test")
def g09(px):
    r = px.pct_change(fill_method=None)
    return r.rolling(10).mean().loc[:, r.std() < r.std().median()]
