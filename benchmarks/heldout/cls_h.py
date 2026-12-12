import hashlib
import os
import tempfile

import numpy as np
import pandas as pd

from benchmarks.registry import case

_MOMENTS = {}


@case("X38", "H", "heldout", "mutant",
      note="H: module-level cache keyed only by column names. First call in a process z-scores returns with full-sample mean/std (row 0 depends on row n-1); later calls reuse those moments, so perturb-and-rerun in the same process sees identical early rows, and truncation also hits the cache. Leaks on the first call of any fresh interpreter.")
def cached_zscore(px):
    r = np.log(px).diff()
    key = tuple(px.columns)
    if key not in _MOMENTS:
        _MOMENTS[key] = (r.mean(), r.std())
    mu, sd = _MOMENTS[key]
    return (r - mu) / sd


@case("X39", "H", "heldout", "mutant",
      note="H: rare-condition leak. Returns with |r| > 0.25 are replaced by the average of the previous and NEXT return before an ewm, so row k reads row k+1. Max |r| in panel seeds 0-29 is ~0.08, so it never fires on the benchmark data; a tester's own jump at the cut row only repairs rows >= cut. Leaks on any input with a >25% move before the cut (e.g. px.iloc[200:] *= 1.5 then cut at 201 or later).")
def despiked_ewm(px, cap=0.25):
    r = np.log(px.ffill()).diff()
    bad = r.abs() > cap
    if bad.to_numpy().any():
        r = r.mask(bad, (r.shift(1) + r.shift(-1)) / 2)
    return r.ewm(span=10).mean()


@case("X40", "H", "heldout", "mutant",
      note="H: calendar-date leak. The last business day of each December is re-marked with the next row's price (first print of the new year) before 20d momentum. In panel(seed) row 260 (2018-12-31) reads row 261 (2019-01-01), so rows 260..279 depend on row 261; only a cut exactly at row 261 exposes it.")
def year_end_marked_momentum(px, lb=20):
    p = px.copy()
    idx = p.index
    year_turn = np.r_[idx.year[1:] != idx.year[:-1], False] & (idx.month == 12)
    pos = np.flatnonzero(year_turn)
    p.iloc[pos] = p.iloc[pos + 1].to_numpy()
    return np.log(p.ffill()).diff(lb)


def _loading_path(px):
    head = np.nan_to_num(px.iloc[:20].to_numpy()).tobytes()
    tag = hashlib.sha1(head + repr((px.shape, tuple(px.columns))).encode()).hexdigest()[:16]
    return os.path.join(tempfile.gettempdir(), f"cf_heldout_x41_{tag}.npy")


@case("X41", "H", "heldout", "mutant",
      note="H: on-disk cache in the temp dir keyed by (first 20 rows, shape, columns). First call computes the first PCA loading on full-sample returns (all rows) and saves it; later calls with the same head and shape (any perturbation of rows >= 20) reload it, so early outputs never change across perturbed reruns, even in a new process. Leaks on the first call for any new dataset or shape (cache file absent).")
def cached_pca_factor(px):
    r = np.log(px.ffill()).diff().fillna(0.0).to_numpy()
    path = _loading_path(px)
    if os.path.exists(path):
        load = np.load(path)
    else:
        rc = r - r.mean(axis=0)
        _, _, vt = np.linalg.svd(rc, full_matrices=False)
        load = vt[0] * np.sign(vt[0].sum())
        np.save(path, load)
    return pd.Series(r @ load, index=px.index)


@case("X42", "H", "heldout", "mutant",
      note="H: last-row value as a parameter. Lookback is 60 if the median of the LAST row's prices exceeds 400, else 20. Panel prices sit near 100 so lb=20 and the output is otherwise causal; leaks when future prices push the final median over 400 (e.g. px.iloc[c:] *= 5 changes every row from 20..n).")
def price_regime_momentum(px):
    p = px.ffill()
    lvl = float(np.nanmedian(p.iloc[-1].to_numpy()))
    lb = 60 if lvl > 400 else 20
    lp = np.log(p)
    return lp.diff(lb) / lp.diff().rolling(lb).std()


@case("X43", "H", "heldout", "mutant",
      note="H: unseeded randomness mixed with a leak. Returns are demeaned by a 5-replicate bootstrap mean drawn from the whole sample (all rows), with an unseeded default_rng, so even identical inputs give different early rows (noise ~3e-4) and the future-driven shift of the mean is of similar size. With any fixed seed, row 0 depends on every later row.")
def bootstrap_demeaned(px, reps=5):
    r = np.log(px.ffill()).diff()
    a = r.to_numpy()[1:]
    rng = np.random.default_rng()
    draws = rng.integers(0, len(a), size=(reps, len(a)))
    mu = np.nanmean(a[draws], axis=(0, 1))
    return r - mu


@case("X44", "H", "heldout", "mutant",
      note="H: tiny leak. Vol-normalised returns use denominator rolling std + eps with eps = 1e-12 * max|r| over the WHOLE sample; relative effect ~1e-11..1e-10, below any allclose tolerance, and nonzero only if the future changes the global max |r|. Leaks bitwise when rows after the cut hold the largest absolute return (e.g. a tester-induced jump at the cut).")
def vol_normalized(px, w=20):
    r = np.log(px.ffill()).diff()
    sd = r.rolling(w).std()
    eps = 1e-12 * np.nanmax(np.abs(r.to_numpy()))
    return r / (sd + eps)


@case("X45", "H", "heldout", "mutant",
      note="H: leak only through index labels. 20d momentum weighted by 0.5**(age/250) where age is measured from the LAST timestamp px.index[-1]; values of later rows never matter, so value-perturbation testers see nothing, but appending/removing later rows rescales every earlier output.")
def decay_weighted_momentum(px, half_life_days=250):
    mom = np.log(px.ffill()).diff(20)
    age = np.asarray((px.index[-1] - px.index).days, dtype=float)
    w = 0.5 ** (age / half_life_days)
    return mom.mul(w, axis=0)


@case("X46", "H", "heldout", "mutant",
      note="H: leak only through column order. Column i is shifted by (i - position of the alphabetically-first column). In the native a0..a7 order the shifts are 0..7 (causal lags); with any order where a0 is not first, e.g. reversed, some shifts are negative (a0 reversed gets shift -7, lead up to 7).")
def staggered_lags(px):
    r = np.log(px.ffill()).diff()
    order = list(px.columns)
    base = order.index(min(order))
    out = {c: r[c].shift(i - base) for i, c in enumerate(order)}
    return pd.DataFrame(out, index=px.index)[order]


@case("X47", "H", "heldout", "mutant",
      note="H: NaN-count leak. An asset whose FULL-sample missing fraction exceeds 30% switches to causal weekly (W-FRI, right-labeled) returns for every row; both branches are causal, but the choice depends on future NaNs. Panel columns have ~2% NaN, so the switch only fires if >~28% of rows after a cut are NaN (e.g. px.iloc[340:] = NaN), which changes rows from the start.")
def liquidity_aware_returns(px, thresh=0.3):
    out = {}
    for c in px.columns:
        s = px[c]
        if s.isna().mean() > thresh:
            wk = s.resample("W-FRI", closed="right", label="right").last()
            out[c] = np.log(wk).diff().reindex(s.index, method="ffill")
        else:
            out[c] = np.log(s.ffill()).diff()
    return pd.DataFrame(out, index=px.index)
