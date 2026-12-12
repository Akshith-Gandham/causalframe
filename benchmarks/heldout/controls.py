import warnings

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.linear_model import LogisticRegression, Ridge

from benchmarks.heldout._util import PurgedWalkForward, index_design, oof_predict, predict_rows
from benchmarks.registry import case


@case("XC01", "D", "heldout", "control",
      note="clean: 5-day trade outcome built with shift(-5) and then shifted back by 5 before the rolling mean, so row t only averages trades resolved by px[t] (correct twin of X22).")
def realized_hit_rate(px, h=5, w=20):
    entry = px.ffill()
    exit_ = entry.shift(-h)
    hit = (exit_ > entry).astype(float).where(exit_.notna())
    known = hit.shift(h)
    return known.rolling(w, min_periods=w // 2).mean()


@case("XC02", "B", "heldout", "control",
      note="clean: local-level Kalman filter run forward in a loop; NaN observations skip the update; state at t uses observations <= t only.")
def kalman_level(px, q=1e-4, obs_var=1e-3):
    y = np.log(px.to_numpy())
    n, m = y.shape
    x = np.full(m, np.nan)
    p = np.ones(m)
    out = np.empty_like(y)
    for t in range(n):
        p = p + q
        seen = ~np.isnan(y[t])
        init = seen & np.isnan(x)
        x[init] = y[t, init]
        p[init] = obs_var
        upd = seen & ~init
        k = p[upd] / (p[upd] + obs_var)
        x[upd] = x[upd] + k * (y[t, upd] - x[upd])
        p[upd] = (1 - k) * p[upd]
        out[t] = x
    return pd.DataFrame(y - out, index=px.index, columns=px.columns)


@case("XC03", "C", "heldout", "control",
      note="clean: expanding mean/std with min_periods=60, shifted by 1 before standardising; row t uses returns <= t-1 for moments and r[t] itself.")
def expanding_zscore(px):
    r = np.log(px).diff()
    mu = r.expanding(min_periods=60).mean().shift(1)
    sd = r.expanding(min_periods=60).std().shift(1)
    return (r - mu) / sd


def _purged5():
    return PurgedWalkForward(horizon=5, start=120, step=63)


@case("XC04", "F", "heldout", "control", cv=(_purged5, 5),
      note="clean: walk-forward with fixed 63-row test blocks from row 120 (boundaries independent of len), train rows t < s-5 so every 5-bar training label ends before the test block start s; features causal; rows < 120 NaN. Prediction is row by row so BLAS batch size cannot perturb low bits under truncation.")
def purged_walkforward(px):
    X, y = index_design(px, 5)
    return pd.Series(oof_predict(lambda: Ridge(alpha=1.0), X, y, _purged5(), rowwise=True), index=px.index)


@case("XC05", "D", "heldout", "control",
      note="clean: logistic model refit at each month's first row p0 on rows t <= p0-6 (5-bar up/down labels fully realised before p0), predicting that month row by row; no splitter object.")
def monthly_refit_direction(px, h=5):
    X, y = index_design(px, h)
    lab = (y > 0).astype(float).where(y.notna())
    okx = X.notna().all(axis=1).to_numpy()
    oky = lab.notna().to_numpy()
    Xa, ya = X.to_numpy(), lab.to_numpy()
    per = px.index.to_period("M")
    starts = np.flatnonzero(np.r_[True, per[1:] != per[:-1]])
    ends = np.r_[starts[1:], len(px)]
    out = np.full(len(px), np.nan)
    for p0, p1 in zip(starts, ends):
        tr = np.arange(0, max(p0 - h, 0))
        tr = tr[okx[tr] & oky[tr]]
        if len(tr) < 60 or len(np.unique(ya[tr])) < 2:
            continue
        clf = LogisticRegression(C=1.0, max_iter=500).fit(Xa[tr], ya[tr])
        te = np.arange(p0, p1)
        te = te[okx[te]]
        if len(te):
            out[te] = predict_rows(clf, Xa[te], proba=True)
    return pd.Series(out, index=px.index)


@case("XC06", "E", "heldout", "control",
      note="clean: groupby calendar-month mean of returns, shifted one month, broadcast back; rows of month M only see completed month M-1.")
def prior_month_mean(px):
    r = np.log(px).diff()
    per = r.index.to_period("M")
    monthly = r.groupby(per).mean()
    return monthly.shift(1).reindex(per).set_axis(r.index)


@case("XC07", "E", "heldout", "control",
      note="clean: W-FRI resample closed/label right, then shift(1, freq='W-FRI') moves each Friday close to the NEXT Friday label; ffill gives rows of week W+1 the close of week W.")
def weekly_close_ratio(px):
    wk = px.resample("W-FRI", closed="right", label="right").last()
    prior = wk.shift(1, freq="W-FRI")
    aligned = prior.reindex(px.index, method="ffill")
    return np.log(px / aligned)


@case("XC08", "E", "heldout", "control",
      note="clean: quarterly mean return (rows <= quarter end) stamped at its availability date qe + 20 BDays and merged with merge_asof backward; rows see a quarter only 20 bdays after it closes.")
def lagged_quarterly_report(px, lag=20):
    r = np.log(px.ffill()).diff()
    q = r.resample("QE").mean()
    q.index = q.index + pd.offsets.BDay(lag)
    q.index.name = "date"
    left = pd.DataFrame({"date": px.index})
    m = pd.merge_asof(left, q.reset_index(), on="date", direction="backward")
    return m.set_index("date")[list(px.columns)]


@case("XC09", "C", "heldout", "control",
      note="clean: only cross-sectional (axis=1) ops at one timestamp: bfill/ffill across assets, rank(axis=1), row demeaning, reversed-column cummax. Row t uses only row t and t-1.")
def cross_section_scores(px):
    r = np.log(px).diff()
    filled = r.bfill(axis=1).ffill(axis=1)
    rk = filled.rank(axis=1, pct=True)
    centered = rk.sub(rk.mean(axis=1), axis=0)
    best_right = filled.iloc[:, ::-1].cummax(axis=1).iloc[:, ::-1]
    return pd.concat({"rank": centered, "best_right": best_right}, axis=1)


@case("XC10", "C", "heldout", "control",
      note="clean: float32 cumulative-sum window sums (cs[t]-cs[t-10]) and a float32 sorted cross-sectional sum; np.cumsum is sequential so bits at row t depend only on rows <= t.")
def float32_window_sum(px, w=10):
    r = np.log(px.ffill()).diff().fillna(0.0).to_numpy(dtype=np.float32)
    cs = np.cumsum(r, axis=0, dtype=np.float32)
    win = np.full_like(cs, np.nan)
    win[w:] = cs[w:] - cs[:-w]
    xs = np.sort(r, axis=1).sum(axis=1, dtype=np.float32)
    return np.column_stack([win, xs])


@case("XC11", "B", "heldout", "control",
      note="clean: per row, trailing 20-row window; uses the nanmedian if that window has >1 NaN, else nanmean. Branch depends on NaNs of past rows only.")
def robust_trailing_center(px, w=20):
    a = np.log(px.to_numpy())
    n, m = a.shape
    out = np.full((n, m), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for t in range(w, n):
            win = a[t - w + 1 : t + 1]
            miss = np.isnan(win).sum(axis=0)
            out[t] = np.where(miss > 1, np.nanmedian(win, axis=0), np.nanmean(win, axis=0))
    return a - out


@case("XC12", "B", "heldout", "control",
      note="clean: EWMA via scipy.signal.lfilter (one-sided IIR) processed in chunks of len(px)//7 with the filter state zi carried across chunks; result is bit-identical to one pass and to any truncation, so the len() dependence is harmless.")
def chunked_ewma(px, alpha=0.1):
    x = np.log(px.ffill()).diff().fillna(0.0).to_numpy()
    n = len(x)
    chunk = max(1, n // 7)
    b, a = [alpha], [1.0, alpha - 1.0]
    zi = np.zeros((1, x.shape[1]))
    out = np.empty_like(x)
    for s in range(0, n, chunk):
        out[s : s + chunk], zi = signal.lfilter(b, a, x[s : s + chunk], axis=0, zi=zi)
    return pd.DataFrame(out, index=px.index, columns=px.columns)


@case("XC13", "G", "heldout", "control",
      note="clean: each month a random 4-asset basket is drawn with an RNG seeded from the previous month's last log-price row; basket return on day t uses rows t-1 and t. Deterministic, past-seeded.")
def random_subset_basket(px, k=4):
    lp = np.log(px.ffill())
    r = lp.diff()
    per = px.index.to_period("M")
    cols = np.asarray(px.columns)
    out = pd.Series(np.nan, index=px.index)
    for p in per.unique():
        rows = np.asarray(per == p)
        past = lp.to_numpy()[np.asarray(per < p)]
        if len(past) == 0:
            continue
        seed = int(np.round(np.nansum(past[-1]) * 1e6)) % (2**32)
        pick = np.random.default_rng(seed).choice(cols, size=k, replace=False)
        out[rows] = r.loc[rows, pick].mean(axis=1).to_numpy()
    return out


_MEMO = {}


@case("XC14", "C", "heldout", "control",
      note="clean: module-level memo of trailing-window 90% quantiles keyed by the exact bytes and shape of the past 30-row window; a hit returns exactly what recomputation would, so state across calls cannot leak.")
def memo_trailing_quantile(px, w=30):
    a = np.log(px.ffill()).diff().to_numpy()
    n, m = a.shape
    out = np.full((n, m), np.nan)
    if len(_MEMO) > 200000:
        _MEMO.clear()
    for t in range(w, n):
        win = a[t - w + 1 : t + 1]
        key = (win.shape, win.tobytes())
        v = _MEMO.get(key)
        if v is None:
            v = np.nanquantile(win, 0.9, axis=0)
            _MEMO[key] = v
        out[t] = v
    return pd.DataFrame(out, index=px.index, columns=px.columns)


@case("XC15", "B", "heldout", "control",
      note="clean: centered rolling(21, min_periods=21) mean shifted by 10 equals the trailing 21-row mean; reverse-shift(-1)-reverse equals shift(1). Looks two-sided, is causal.")
def recentered_trend(px, w=21):
    lp = np.log(px)
    trail = lp.rolling(w, center=True, min_periods=w).mean().shift(w // 2)
    prev = lp.iloc[::-1].shift(-1).iloc[::-1]
    return pd.concat({"gap": lp - trail, "ret": lp - prev}, axis=1)
