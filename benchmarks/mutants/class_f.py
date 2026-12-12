import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit, cross_val_predict
from sklearn.preprocessing import StandardScaler

from benchmarks.mutants.helpers import lag_matrix, oof
from benchmarks.registry import case

H = 5


def _xy(px):
    m = px.pct_change(fill_method=None).mean(axis=1).fillna(0.0)
    y = m.rolling(H).sum().shift(-H).to_numpy()
    return m, lag_matrix(m, 5), y


@case("F01", "F", "dev", cv=(lambda: KFold(5, shuffle=True, random_state=0), H))
def f01(px):
    m, X, y = _xy(px)
    ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    out = np.full(len(y), np.nan)
    out[ok] = cross_val_predict(Ridge(1.0), X[ok], y[ok], cv=KFold(5, shuffle=True, random_state=0))
    return out


@case("F02", "F", "dev", cv=(lambda: TimeSeriesSplit(5), H))
def f02(px):
    m, X, y = _xy(px)
    return oof(X, y, TimeSeriesSplit(5), Ridge(1.0))


@case("F03", "F", "dev", cv=(lambda: TimeSeriesSplit(5, gap=H), H))
def f03(px):
    m, X, y = _xy(px)
    Xs = np.where(np.isnan(X), 0.0, X)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(Xs)
    Xs[np.isnan(X).any(axis=1)] = np.nan
    return oof(Xs, y, TimeSeriesSplit(5, gap=H), Ridge(1.0))


@case("F04", "F", "test", cv=(lambda: KFold(5), H))
def f04(px):
    m, X, y = _xy(px)
    return oof(X, y, KFold(5), Ridge(1.0))


@case("F05", "F", "test", cv=(lambda: TimeSeriesSplit(6), H))
def f05(px):
    m, X, y = _xy(px)
    return oof(X, y, TimeSeriesSplit(6), Ridge(1.0))


@case("F06", "F", "test", cv=(lambda: TimeSeriesSplit(5, gap=2), H))
def f06(px):
    m, X, y = _xy(px)
    return oof(X, y, TimeSeriesSplit(5, gap=2), Ridge(1.0))


@case("F07", "F", "test", cv=(lambda: TimeSeriesSplit(5, gap=H), H))
def f07(px):
    m, X, y = _xy(px)
    Xf = np.where(np.isnan(X), 0.0, X)
    ok = ~np.isnan(y)
    sel = SelectKBest(f_regression, k=3).fit(Xf[ok], y[ok])
    Xk = sel.transform(Xf)
    Xk[np.isnan(X).any(axis=1)] = np.nan
    return oof(Xk, y, TimeSeriesSplit(5, gap=H), Ridge(1.0))


@case("F08", "F", "test", cv=(lambda: KFold(5, shuffle=True, random_state=1), H))
def f08(px):
    m, X, y = _xy(px)
    ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    out = np.full(len(y), np.nan)
    out[ok] = cross_val_predict(Ridge(10.0), X[ok], y[ok], cv=5)
    return out


@case("F09", "F", "test", cv=(lambda: _group_cv(), H))
def f09(px):
    m, X, y = _xy(px)
    groups = np.arange(len(y)) // 50
    ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    out = np.full(len(y), np.nan)
    out[ok] = cross_val_predict(Ridge(1.0), X[ok], y[ok], cv=GroupKFold(5), groups=groups[ok])
    return out


def _group_cv():
    class G:
        def split(self, idx):
            groups = np.arange(len(idx)) // 50
            for tr, te in GroupKFold(5).split(idx, groups=groups):
                yield tr, te

    return G()


@case("F10", "F", "test", cv=(lambda: TimeSeriesSplit(4, gap=1), H))
def f10(px):
    m, X, y = _xy(px)
    return oof(X, y, TimeSeriesSplit(4, gap=1), Ridge(0.1))
