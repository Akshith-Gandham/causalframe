import numpy as np
import pandas as pd
from scipy.signal import detrend
from scipy.stats import zscore
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from benchmarks.mutants.helpers import mom, xrank
from benchmarks.registry import case


def _r(px):
    return px.pct_change(fill_method=None).fillna(0.0)


@case("C01", "C", "dev")
def c01(px):
    r = _r(px)
    return (r - r.mean()) / r.std()


@case("C02", "C", "dev")
def c02(px):
    f = mom(px, 10).fillna(0.0)
    s = MinMaxScaler()
    return pd.DataFrame(s.fit_transform(f), index=px.index, columns=px.columns)


@case("C03", "C", "dev")
def c03(px):
    r = _r(px).to_numpy()
    m = r.mean(axis=1)
    beta = np.cov(r.T, m)[:-1, -1] / m.var()
    return pd.DataFrame(r - m[:, None] * beta, index=px.index, columns=px.columns)


@case("C04", "C", "test")
def c04(px):
    r = _r(px)
    return (r / r.abs().max()).rolling(5).mean()


@case("C05", "C", "test")
def c05(px):
    scaler = StandardScaler()
    f = mom(px, 20).fillna(0.0)
    return pd.DataFrame(scaler.fit_transform(f), index=px.index, columns=px.columns)


@case("C06", "C", "test")
def c06(px):
    r = _r(px).to_numpy()
    p = PCA(n_components=1).fit(r)
    comp = r @ p.components_[0]
    return pd.DataFrame(r - np.outer(comp, p.components_[0]), index=px.index, columns=px.columns)


@case("C07", "C", "test")
def c07(px):
    r = _r(px)
    return pd.DataFrame(zscore(r.to_numpy(), axis=0), index=px.index, columns=px.columns)


@case("C08", "C", "test")
def c08(px):
    y = np.log(px.ffill().bfill().iloc[:, 0].to_numpy())
    x = np.log(px.ffill().bfill().iloc[:, 1].to_numpy())
    b = np.polyfit(x, y, 1)[0]
    return pd.Series(y - b * x, index=px.index)


@case("C09", "C", "test")
def c09(px):
    r = _r(px)
    hi = r.abs() > r.abs().quantile(0.95)
    return r.where(~hi, 0.0).rolling(5).sum()


@case("C10", "C", "test")
def c10(px):
    f = np.log(px.ffill().bfill()).to_numpy()
    return pd.DataFrame(detrend(f, axis=0), index=px.index, columns=px.columns)
