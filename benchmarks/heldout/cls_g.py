import numpy as np
import pandas as pd

from benchmarks.registry import case


@case("X34", "G", "heldout", "mutant",
      note="data-quality screen keeps assets whose missing-count over the FULL sample is <= median; basket membership for every row depends on future NaN pattern (visible to NaN injection, not value scaling).")
def quality_screened_basket(px):
    miss = px.isna().sum()
    keep = miss[miss <= miss.median()].index
    r = np.log(px[keep].ffill()).diff()
    return r.mean(axis=1)


@case("X35", "G", "heldout", "mutant",
      note="each series rebased to its last valid price (back-adjust to latest); row t divides by the final row's value.")
def rebased_to_latest(px):
    p = px.ffill()
    anchor = p.apply(lambda s: s.loc[s.last_valid_index()])
    return p.div(anchor)


@case("X36", "G", "heldout", "mutant",
      note="universe = 4 assets with best full-sample Sharpe; other columns NaN for all rows; selection depends on all rows.")
def best_sharpe_assets(px, k=4):
    r = np.log(px.ffill()).diff()
    sr = r.mean() / r.std()
    chosen = sr.nlargest(k).index
    out = r.copy()
    out.loc[:, ~out.columns.isin(chosen)] = np.nan
    return out


@case("X37", "G", "heldout", "mutant",
      note="monthly index membership (top 4 by price) is decided on the month's LAST close but applied from the month's first day; row t reads to its month end.")
def monthly_top_half(px):
    p = px.ffill()
    per = p.index.to_period("M")
    month_end_px = p.groupby(per).last()
    member = month_end_px.rank(axis=1, ascending=False) <= 4
    mask = member.reindex(per).to_numpy()
    r = np.log(p).diff()
    return r.where(mask).mean(axis=1)
