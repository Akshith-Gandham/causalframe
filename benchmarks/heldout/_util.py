import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def index_design(px, h, wide=False):
    lp = np.log(px.ffill())
    r = lp.diff()
    cols = {
        "r1": r.mean(axis=1),
        "m5": lp.diff(5).mean(axis=1),
        "m20": lp.diff(20).mean(axis=1),
        "vol20": r.rolling(20).std().mean(axis=1),
        "disp": r.std(axis=1),
        "rev10": (lp - lp.rolling(10).mean()).mean(axis=1),
    }
    if wide:
        for c in px.columns:
            cols[f"m5_{c}"] = lp[c].diff(5)
    X = pd.DataFrame(cols, index=px.index)
    lvl = lp.mean(axis=1)
    y = lvl.shift(-h) - lvl
    return X, y


def predict_rows(model, A, proba=False):
    f = model.predict_proba if proba else model.predict
    out = np.array([f(A[i : i + 1]) for i in range(len(A))])
    return out[:, 0, 1] if proba else out[:, 0]


def oof_predict(make_model, X, y, splitter, min_train=30, rowwise=False):
    pred = np.full(len(X), np.nan)
    ok_x = X.notna().all(axis=1).to_numpy()
    ok_y = y.notna().to_numpy()
    for tr, te in splitter.split(X):
        tr = tr[ok_x[tr] & ok_y[tr]]
        te = te[ok_x[te]]
        if len(tr) < min_train or len(te) == 0:
            continue
        model = make_model().fit(X.iloc[tr].to_numpy(), y.iloc[tr].to_numpy())
        Xte = X.iloc[te].to_numpy()
        pred[te] = predict_rows(model, Xte) if rowwise else model.predict(Xte)
    return pred


class BlockGroupKFold:
    def __init__(self, n_splits=5, block=21):
        self.n_splits = n_splits
        self.block = block

    def split(self, X, y=None, groups=None):
        g = np.arange(len(X)) // self.block
        yield from GroupKFold(n_splits=self.n_splits).split(X, groups=g)


class PurgedWalkForward:
    def __init__(self, horizon, start=120, step=63):
        self.horizon = horizon
        self.start = start
        self.step = step

    def split(self, X, y=None, groups=None):
        n = len(X)
        for s in range(self.start, n, self.step):
            train = np.arange(0, s - self.horizon)
            test = np.arange(s, min(s + self.step, n))
            yield train, test
