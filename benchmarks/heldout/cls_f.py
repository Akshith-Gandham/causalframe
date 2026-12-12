import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from benchmarks.heldout._util import BlockGroupKFold, index_design, oof_predict
from benchmarks.registry import case


def _shuffled_kf():
    return KFold(n_splits=5, shuffle=True, random_state=0)


def _tss_plain():
    return TimeSeriesSplit(n_splits=5)


def _tss_gap5():
    return TimeSeriesSplit(n_splits=5, gap=5)


def _blocks():
    return BlockGroupKFold(n_splits=5, block=21)


@case("X29", "F", "heldout", "mutant", cv=(_shuffled_kf, 5),
      note="OOF Ridge predictions of 5d forward index return with shuffled KFold: each test row's model is trained on rows interleaved before and after it (and overlapping labels); lead: whole sample.")
def shuffled_oof(px):
    X, y = index_design(px, 5)
    return pd.Series(oof_predict(lambda: Ridge(alpha=1.0), X, y, _shuffled_kf()), index=px.index)


@case("X30", "F", "heldout", "mutant", cv=(_tss_plain, 10),
      note="TimeSeriesSplit with no gap and a 10-bar label: the last 9 training labels read prices up to train_end+10, inside the test block; test rows train_end+1..train_end+9 depend on later rows (lead up to 9).")
def unpurged_walkforward(px):
    X, y = index_design(px, 10)
    return pd.Series(oof_predict(lambda: Ridge(alpha=0.1), X, y, _tss_plain()), index=px.index)


@case("X31", "F", "heldout", "mutant", cv=(_tss_gap5, 5),
      note="splits are purged (gap=5 for h=5) but StandardScaler is fit on all rows before splitting; scale-sensitive KNN predictions at every test row depend on feature moments of the whole sample.")
def prescaled_walkforward(px):
    X, y = index_design(px, 5)
    Xs = pd.DataFrame(StandardScaler().fit_transform(X.to_numpy()), index=X.index, columns=X.columns)
    return pd.Series(oof_predict(lambda: KNeighborsRegressor(15), Xs, y, _tss_gap5()), index=px.index)


@case("X32", "F", "heldout", "mutant", cv=(_tss_gap5, 5),
      note="SelectKBest(f_regression, k=4) chosen on all labeled rows before a purged walk-forward; the feature subset used for every fold depends on future labels (discrete leak).")
def preselected_walkforward(px):
    X, y = index_design(px, 5, wide=True)
    ok = (X.notna().all(axis=1) & y.notna()).to_numpy()
    sel = SelectKBest(f_regression, k=4).fit(X.to_numpy()[ok], y.to_numpy()[ok])
    Xk = X.loc[:, sel.get_support()]
    return pd.Series(oof_predict(LinearRegression, Xk, y, _tss_gap5()), index=px.index)


@case("X33", "F", "heldout", "mutant", cv=(_blocks, 21),
      note="GroupKFold over 21-row blocks treated as leak-proof, but groups are not ordered in time: earlier blocks are predicted by forests trained on later blocks, and 21-bar labels also straddle block edges.")
def block_group_forest(px):
    X, y = index_design(px, 21)
    make = lambda: RandomForestRegressor(n_estimators=40, min_samples_leaf=10, random_state=0, n_jobs=1)
    return pd.Series(oof_predict(make, X, y, _blocks()), index=px.index)
