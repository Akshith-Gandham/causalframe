import numpy as np
import pandas as pd

from benchmarks.registry import case


@case("X24", "E", "heldout", "mutant",
      note="returns demeaned by their calendar-month mean via groupby(period).transform; row t reads all rows to its month end (lead up to ~22).")
def month_relative(px):
    r = np.log(px).diff()
    per = r.index.to_period("M")
    return r - r.groupby(per).transform("mean")


@case("X25", "E", "heldout", "mutant",
      note="resample('W-FRI', closed='right', label='left'): the bin ending this Friday is labeled LAST Friday, so after ffill reindex rows from last Fri to Thu get this Friday's close (lead up to 5).")
def weekly_anchor_ratio(px):
    wk = px.resample("W-FRI", closed="right", label="left").last()
    anchor = wk.reindex(px.index, method="ffill")
    return np.log(px / anchor)


@case("X26", "E", "heldout", "mutant",
      note="month-end 20d momentum joined to daily rows with merge_asof(direction='nearest'): rows in the back half of a month take the upcoming month-end value (lead up to ~11).")
def month_end_signal_nearest(px):
    sig = np.log(px.ffill()).diff(20).resample("BME").last()
    sig.index.name = "date"
    left = pd.DataFrame({"date": px.index})
    m = pd.merge_asof(left, sig.reset_index(), on="date", direction="nearest")
    return m.set_index("date")[list(px.columns)]


@case("X27", "E", "heldout", "mutant",
      note="report-reaction value lp[qe+20] - lp[qe] is stamped at the quarter-end (event) date, not the report date qe+20; merge_asof backward then gives rows qe..qe+19 a value built from row qe+20 (lead up to 20).")
def report_reaction_by_period(px, lag=20):
    lp = np.log(px.ffill())
    qe = lp.resample("QE").last().index
    pos = lp.index.searchsorted(qe, side="right") - 1
    stamps, vals = [], []
    for p in pos:
        if p < 0 or p + lag >= len(lp):
            continue
        stamps.append(lp.index[p])
        vals.append((lp.iloc[p + lag] - lp.iloc[p]).to_numpy())
    rep = pd.DataFrame(vals, index=pd.DatetimeIndex(stamps, name="date"), columns=px.columns)
    left = pd.DataFrame({"date": px.index})
    m = pd.merge_asof(left, rep.reset_index(), on="date", direction="backward")
    return m.set_index("date")[list(px.columns)]


@case("X28", "E", "heldout", "mutant",
      note="drawdown measured against the calendar-year maximum (groupby(year).transform('max')); row t reads every row to Dec 31 of its year.")
def drawdown_from_year_high(px):
    p = px.ffill()
    hi = p.groupby(p.index.year).transform("max")
    return p / hi - 1.0
