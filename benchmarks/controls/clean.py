import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from benchmarks.mutants.helpers import lag_matrix, mom, next_ret, oof, xrank
from benchmarks.registry import case

H = 5


def _kalman(x, q=1e-4, r=1e-2):
    xs = np.nan_to_num(x, nan=0.0)
    est, p = xs[0], 1.0
    out = np.empty_like(xs)
    for i in range(len(xs)):
        p = p + q
        if not np.isnan(x[i]):
            k = p / (p + r)
            est = est + k * (xs[i] - est)
            p = (1 - k) * p
        out[i] = est
    return out


def _mkt(px):
    return px.pct_change(fill_method=None).mean(axis=1).fillna(0.0)


@case("K01", "ctl", "dev", "control")
def k01(px):
    lp = np.log(px.ffill()).to_numpy()
    return pd.DataFrame(np.column_stack([_kalman(lp[:, j]) for j in range(lp.shape[1])]), index=px.index, columns=px.columns)


@case("K02", "ctl", "dev", "control")
def k02(px):
    r = px.pct_change(fill_method=None)
    return (r - r.expanding(20).mean()) / r.expanding(20).std()


@case("K03", "ctl", "dev", "control")
def k03(px):
    w = max(5, len(px) // 25)
    return px.pct_change(fill_method=None).rolling(w, min_periods=3).mean()


@case("K04", "ctl", "dev", "control")
def k04(px):
    lbl = next_ret(px, H)
    realized = lbl.shift(H)
    return realized.rolling(20).mean()


@case("K05", "ctl", "dev", "control")
def k05(px):
    m = px.resample("ME").last()
    return (px / m.reindex(px.index, method="ffill") - 1)


@case("K06", "ctl", "dev", "control")
def k06(px):
    m = _mkt(px)
    X, y = lag_matrix(m), m.rolling(H).sum().shift(-H).to_numpy()
    out = np.full(len(m), np.nan)
    for t in range(150, len(m), 50):
        tr = np.arange(0, t - H)
        tr = tr[~np.isnan(y[tr]) & ~np.isnan(X[tr]).any(axis=1)]
        te = np.arange(t, min(t + 50, len(m)))
        te = te[~np.isnan(X[te]).any(axis=1)]
        out[te] = Ridge(1.0).fit(X[tr], y[tr]).predict(X[te])
    return out


@case("K07", "ctl", "test", "control")
def k07(px):
    r = px.pct_change(fill_method=None)
    grp = np.array([0, 0, 0, 0, 1, 1, 1, 1])[: px.shape[1]]
    out = r.copy()
    for g in np.unique(grp):
        cols = np.flatnonzero(grp == g)
        out.iloc[:, cols] = r.iloc[:, cols].sub(r.iloc[:, cols].mean(axis=1), axis=0).to_numpy()
    return out.shift(1)


@case("K08", "ctl", "test", "control", cv=(lambda: TimeSeriesSplit(5, gap=H), H))
def k08(px):
    m = _mkt(px)
    X, y = lag_matrix(m), m.rolling(H).sum().shift(-H).to_numpy()
    return oof(X, y, TimeSeriesSplit(5, gap=H), Ridge(1.0))


@case("K09", "ctl", "test", "control")
def k09(px):
    r = px.pct_change(fill_method=None).fillna(0.0).to_numpy().astype(np.float32)
    c = np.cumsum(r, axis=0, dtype=np.float32)
    w = 20
    s = c.copy()
    s[w:] = c[w:] - c[:-w]
    return pd.DataFrame(s.astype(np.float64), index=px.index, columns=px.columns)


@case("K10", "ctl", "test", "control")
def k10(px):
    r = px.pct_change(fill_method=None)
    per = px.index.to_period("M")
    prev = r.groupby(per).mean().shift(1)
    return prev.reindex(per).set_axis(px.index)


@case("K11", "ctl", "test", "control")
def k11(px):
    r = px.pct_change(fill_method=None)
    return r.expanding(30).apply(lambda a: float((a[-1] > a).mean()), raw=True)


@case("K12", "ctl", "test", "control")
def k12(px):
    r = px.pct_change(fill_method=None)
    vol = r.ewm(span=30).std().shift(1)
    return r / vol


@case("K13", "ctl", "test", "control")
def k13(px):
    r = px.pct_change(fill_method=None)
    return r.sub(r.mean(axis=1), axis=0).div(r.std(axis=1), axis=0)


@case("K14", "ctl", "test", "control")
def k14(px):
    r = px.pct_change(fill_method=None)
    m = r.mean(axis=1)
    mb, mv = m.rolling(60).mean(), m.rolling(60).var()
    cov = r.mul(m, axis=0).rolling(60).mean() - r.rolling(60).mean().mul(mb, axis=0)
    beta = cov.div(mv, axis=0).shift(1)
    return r - beta.mul(m, axis=0)


@case("K15", "ctl", "test", "control")
def k15(px):
    f = px.ffill()
    r = np.log(f).diff().dropna(how="all").reindex(px.index)
    return r.rolling(10).mean()


@case("K16", "ctl", "test", "control")
def k16(px):
    r = px.pct_change(fill_method=None)
    lo = r.expanding(60).quantile(0.01)
    hi = r.expanding(60).quantile(0.99)
    return r.clip(lower=lo, upper=hi, axis=0)


@case("K17", "ctl", "test", "control")
def k17(px):
    r = px.pct_change(fill_method=None).fillna(0.0).to_numpy()
    out = np.zeros_like(r)
    state = np.zeros(r.shape[1])
    for i in range(len(r)):
        out[i] = state
        state = np.where(r[i] > 0.01, 1.0, np.where(r[i] < -0.01, -1.0, state))
    return pd.DataFrame(out, index=px.index, columns=px.columns)


@case("K18", "ctl", "test", "control")
def k18(px):
    first = float(np.nan_to_num(px.iloc[0, 0]))
    rng = np.random.default_rng(int(first * 1e6) % (2**31))
    noise = rng.normal(0, 1e-3, px.shape)
    return px.pct_change(fill_method=None) + noise


@case("K19", "ctl", "test", "control")
def k19(px):
    r = px.pct_change(fill_method=None)
    h = 5
    lbl = r.rolling(h).sum().shift(-h)
    return lbl.shift(h + 1).ewm(span=20).mean()


@case("K20", "ctl", "test", "control")
def k20(px):
    lp = np.log(px.ffill()).to_numpy()
    out = np.zeros_like(lp)
    for j in range(lp.shape[1]):
        lvl, trd, p = lp[0, j], 0.0, np.eye(2)
        for i in range(len(lp)):
            lvl, p = lvl + trd, p + np.diag([1e-4, 1e-6])
            k = p[:, 0] / (p[0, 0] + 1e-2)
            e = lp[i, j] - lvl
            lvl, trd = lvl + k[0] * e, trd + k[1] * e
            p = p - np.outer(k, p[0])
            out[i, j] = trd
    return pd.DataFrame(out, index=px.index, columns=px.columns)


@case("K21", "ctl", "test", "control")
def k21(px):
    sc = StandardScaler()
    f = mom(px, 20).fillna(0.0)
    out = np.zeros(f.shape)
    for t in range(100, len(f), 25):
        sc.fit(f.iloc[:t])
        out[t : t + 25] = sc.transform(f.iloc[t : t + 25])
    return xrank(pd.DataFrame(out, index=px.index, columns=px.columns))
