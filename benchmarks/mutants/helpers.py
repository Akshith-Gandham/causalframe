import numpy as np
import pandas as pd


def ret(px):
    return px.pct_change(fill_method=None)


def mom(px, w=20):
    return px.pct_change(w, fill_method=None)


def xrank(sig):
    return sig.rank(axis=1, pct=True)


def next_ret(px, h=1):
    return px.pct_change(h, fill_method=None).shift(-h)


def merge_fwd(px, other):
    left = px.reset_index().rename(columns={"index": "t"})
    right = other.reset_index().rename(columns={"index": "t"})
    m = pd.merge_asof(left, right, on="t", direction="forward", suffixes=("", "_o"))
    return m.set_index("t")


def sma(px, w=10):
    return px.rolling(w, min_periods=3).mean()


def lead_array(a, k):
    return np.concatenate([a[k:], np.full((k,) + a.shape[1:], np.nan)])


def oof(X, y, splitter, model):
    out = np.full(len(y), np.nan)
    for tr, te in splitter.split(X):
        tr = tr[~np.isnan(y[tr]) & ~np.isnan(X[tr]).any(axis=1)]
        te_ok = te[~np.isnan(X[te]).any(axis=1)]
        if len(tr) < 30 or len(te_ok) == 0:
            continue
        model.fit(X[tr], y[tr])
        out[te_ok] = model.predict(X[te_ok])
    return out


def lag_matrix(m, p=5):
    return np.column_stack([m.shift(i).to_numpy() for i in range(1, p + 1)])
