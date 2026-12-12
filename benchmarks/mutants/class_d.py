import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from benchmarks.mutants.helpers import lag_matrix, lead_array, mom, next_ret
from benchmarks.registry import case


def _mkt(px):
    return px.pct_change(fill_method=None).mean(axis=1).fillna(0.0)


@case("D01", "D", "dev")
def d01(px):
    fwd_ret = px.pct_change(5, fill_method=None).shift(-5)
    return mom(px, 20) + fwd_ret


@case("D02", "D", "dev")
def d02(px):
    m = _mkt(px)
    X, y = lag_matrix(m), m.shift(-1).to_numpy()
    ok = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    mdl = Ridge(1e-3).fit(X[ok], y[ok])
    out = np.full(len(m), np.nan)
    out[~np.isnan(X).any(axis=1)] = mdl.predict(X[~np.isnan(X).any(axis=1)])
    return out


@case("D03", "D", "dev")
def d03(px):
    r = px.pct_change(fill_method=None).to_numpy()
    nxt = np.roll(r, -1, axis=0)
    return pd.DataFrame(nxt * np.abs(r), index=px.index, columns=px.columns)


@case("D04", "D", "test")
def d04(px):
    h = 5
    lbl = px.pct_change(h, fill_method=None).shift(-h)
    return lbl.rolling(20).mean()


@case("D05", "D", "test")
def d05(px):
    r = px.pct_change(fill_method=None)
    return r.rolling(20).corr(r.shift(-1).mean(axis=1))


@case("D06", "D", "test")
def d06(px):
    m = _mkt(px)
    X, y = lag_matrix(m), (m.shift(-1) > 0).astype(float).where(m.shift(-1).notna()).to_numpy()
    rows = ~np.isnan(X).any(axis=1)
    ok = rows & ~np.isnan(y)
    mdl = HistGradientBoostingRegressor(max_iter=40, max_depth=3).fit(X[ok], y[ok])
    out = np.full(len(m), np.nan)
    out[rows] = mdl.predict(X[rows])
    return out


@case("D07", "D", "test")
def d07(px):
    r = px.pct_change(fill_method=None)
    fv = r.rolling(20).std().to_numpy()
    return pd.DataFrame(lead_array(fv, 20), index=px.index, columns=px.columns)


@case("D08", "D", "test")
def d08(px):
    r = px.pct_change(fill_method=None)
    sign_next = np.sign(next_ret(px, 1))
    return r.rolling(10).mean() * (1 + sign_next.rolling(5).mean())


@case("D09", "D", "test")
def d09(px):
    r = px.pct_change(fill_method=None).fillna(0.0)
    best = r.rolling(60).corr(r.shift(-1)).abs().fillna(-1).idxmax(axis=1)
    return pd.Series(best.map({c: i for i, c in enumerate(px.columns)}).to_numpy(), index=px.index)


@case("D10", "D", "test")
def d10(px):
    m = _mkt(px)
    y = m.shift(-3).to_numpy()
    X = lag_matrix(m, 3)
    rows = ~np.isnan(X).any(axis=1)
    ok = rows & ~np.isnan(y)
    mdl = Ridge(1.0).fit(X[ok], y[ok])
    out = np.full(len(m), np.nan)
    out[rows] = mdl.predict(X[rows])
    return pd.Series(out, index=px.index).ewm(span=3).mean()
