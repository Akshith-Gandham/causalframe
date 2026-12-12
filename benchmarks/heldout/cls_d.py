import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor

from benchmarks.heldout._util import index_design
from benchmarks.registry import case


def _index_level(px):
    return np.log(px.ffill()).mean(axis=1)


@case("X19", "D", "heldout", "mutant",
      note="LinearRegression of the 5-day forward index return on causal features, fit once on all labeled rows (labels read up to row n-1), then predicted in-sample for every row.")
def insample_ols_forecast(px, h=5):
    lvl = _index_level(px)
    X = np.column_stack([lvl.diff(1), lvl.diff(5), lvl.diff(20), np.log(px.ffill()).diff().std(axis=1)])
    y = (lvl.shift(-h) - lvl).to_numpy()
    okx = ~np.isnan(X).any(axis=1)
    ok = okx & ~np.isnan(y)
    model = LinearRegression().fit(X[ok], y[ok])
    pred = np.full(len(px), np.nan)
    pred[okx] = model.predict(X[okx])
    return pd.Series(pred, index=px.index)


@case("X20", "D", "heldout", "mutant",
      note="target encoding: bucket = weekday x sign(today's return) (causal), encoded with the full-sample mean of the NEXT-day return in that bucket (lead: whole sample, incl. own t+1).")
def bucket_target_encoding(px):
    r = np.log(px.ffill()).diff()
    nxt = r.shift(-1)
    dow = np.asarray(px.index.dayofweek)
    out = {}
    for c in px.columns:
        key = pd.Series(dow * 2 + (r[c] > 0).astype(int).to_numpy(), index=px.index)
        enc = nxt[c].groupby(key).transform("mean")
        out[c] = enc.where(r[c].notna())
    return pd.DataFrame(out, index=px.index)


def _kf5():
    return KFold(n_splits=5)


@case("X21", "D", "heldout", "mutant", cv=(_kf5, 5),
      note="stacking: base Ridge/KNN out-of-fold preds via unshuffled KFold(5) (folds before a row are trained on later folds), meta LinearRegression fit on all OOF preds; every labeled row depends on future labels.")
def stacked_forecast(px, h=5):
    X, y = index_design(px, h)
    ok = (X.notna().all(axis=1) & y.notna()).to_numpy()
    Xo, yo = X.to_numpy()[ok], y.to_numpy()[ok]
    base = np.column_stack([
        cross_val_predict(m, Xo, yo, cv=_kf5()) for m in (Ridge(alpha=1.0), KNeighborsRegressor(20))
    ])
    meta = LinearRegression().fit(base, yo)
    out = np.full(len(px), np.nan)
    out[ok] = meta.predict(base)
    return pd.Series(out, index=px.index)


@case("X22", "D", "heldout", "mutant",
      note="trailing 20-day hit rate of 5-day trades, but the trade entered at t is only resolved at t+5; row t averages outcomes that need px up to t+5 (lead 5).")
def trailing_hit_rate(px, h=5, w=20):
    entry = px.ffill()
    exit_ = entry.shift(-h)
    win = (exit_ > entry).astype(float).where(exit_.notna())
    return win.rolling(w, min_periods=w // 2).mean()


@case("X23", "D", "heldout", "mutant",
      note="KNN analog forecaster fit on all (feature, next-day return) pairs and queried in-sample: each row's own label (t+1) is among its neighbours, plus later rows' labels.")
def neighbour_analog(px, k=10):
    lvl = _index_level(px)
    feats = np.column_stack([lvl.diff(1), lvl.diff(5), lvl.diff(20)])
    y = (lvl.shift(-1) - lvl).to_numpy()
    okx = ~np.isnan(feats).any(axis=1)
    ok = okx & ~np.isnan(y)
    knn = KNeighborsRegressor(k).fit(feats[ok], y[ok])
    out = np.full(len(px), np.nan)
    out[okx] = knn.predict(feats[okx])
    return pd.Series(out, index=px.index)
