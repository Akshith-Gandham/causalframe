import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from benchmarks.registry import case


@case("X13", "C", "heldout", "mutant",
      note="StandardScaler fit on the whole feature history (mom20, rev5, vol20): every row is scaled with mean/std over all 500 rows.")
def scaled_features(px):
    lp = np.log(px.ffill())
    feats = pd.concat({"mom": lp.diff(20), "rev": lp.diff(5), "vol": lp.diff().rolling(20).std()}, axis=1)
    z = StandardScaler().fit_transform(feats.to_numpy())
    return pd.DataFrame(z, index=px.index, columns=feats.columns)


@case("X14", "C", "heldout", "mutant",
      note="PCA fit on full-sample returns, scores = projection on loadings from all rows (lead: whole sample).")
def pca_scores(px, k=3):
    r = np.log(px.ffill()).diff().fillna(0.0).to_numpy()
    pca = PCA(n_components=k).fit(r)
    return pd.DataFrame(pca.transform(r), index=px.index)


@case("X15", "C", "heldout", "mutant",
      note="shock flags use per-asset 2.5/97.5 percentiles over the full sample as thresholds, then ewm; thresholds depend on all rows (discrete: only rows near threshold flip).")
def shock_flags(px, q=97.5):
    r = np.log(px).diff()
    a = r.to_numpy()
    hi = np.nanpercentile(a, q, axis=0)
    lo = np.nanpercentile(a, 100 - q, axis=0)
    flags = np.where(a > hi, 1.0, np.where(a < lo, -1.0, 0.0))
    flags[np.isnan(a)] = np.nan
    return pd.DataFrame(flags, index=px.index, columns=px.columns).ewm(span=10, ignore_na=True).mean()


@case("X16", "C", "heldout", "mutant",
      note="alpha/beta vs equal-weight market estimated by lstsq on all complete rows; residual at row t uses coefficients from the whole sample.")
def residual_returns(px):
    r = np.log(px.ffill()).diff()
    mkt = r.mean(axis=1)
    ok = r.notna().all(axis=1).to_numpy()
    A = np.column_stack([np.ones(ok.sum()), mkt.to_numpy()[ok]])
    coef, *_ = np.linalg.lstsq(A, r.to_numpy()[ok], rcond=None)
    fitted = coef[0][None, :] + mkt.to_numpy()[:, None] * coef[1][None, :]
    return r - fitted


def _pct_rank(s):
    return s.rank(pct=True)


@case("X17", "C", "heldout", "mutant",
      note="intended cross-sectional rank but DataFrame.apply defaults to axis=0, so each asset's 60d momentum is ranked against its own full history (lead: whole sample).")
def momentum_quantile(px):
    mom = np.log(px.ffill()).diff(60)
    return mom.apply(_pct_rank) - 0.5


@case("X18", "C", "heldout", "mutant",
      note="rolling(20) demeaning is causal but the denominator is the full-sample std of returns per asset (lead: whole sample).")
def mixed_zscore(px, w=20):
    r = np.log(px).diff()
    dev = r - r.rolling(w, min_periods=w // 2).mean()
    return dev / r.std(ddof=1)
