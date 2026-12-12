import numpy as np
import pandas as pd
from scipy import ndimage, signal
from scipy.interpolate import UnivariateSpline

from benchmarks.registry import case


@case("X07", "B", "heldout", "mutant",
      note="bfill(limit=3) before ffill: a missing price at t is filled from the next print t+1..t+3, so returns at t and t+1 read up to 3 rows ahead (leak only at/after NaN rows).")
def gap_filled_returns(px):
    filled = px.bfill(limit=3).ffill()
    return np.log(filled).diff()


class _Smoother:
    def __init__(self, span=21, center=True):
        self.span = span
        self.center = center

    def __call__(self, s):
        return s.rolling(self.span, center=self.center, min_periods=self.span // 2).median()


@case("X08", "B", "heldout", "mutant",
      note="rolling median with center=True (default of helper class), span 21: row t reads rows up to t+10.")
def median_detrend(px):
    lp = np.log(px)
    return lp - lp.apply(_Smoother())


@case("X09", "B", "heldout", "mutant",
      note="smoothing UnivariateSpline fit to the whole log-price path; the derivative at every row depends on all rows (lead: whole sample).")
def spline_slope(px):
    t = np.arange(len(px), dtype=float)
    out = {}
    for c in px.columns:
        s = np.log(px[c]).to_numpy()
        ok = ~np.isnan(s)
        spl = UnivariateSpline(t[ok], s[ok], k=3, s=ok.sum() * 4e-4)
        out[c] = spl.derivative()(t)
    return pd.DataFrame(out, index=px.index)


@case("X10", "B", "heldout", "mutant",
      note="scipy.signal.filtfilt (forward-backward IIR Butterworth): the backward pass makes every row depend on all later rows.")
def zero_phase_cycle(px):
    b, a = signal.butter(2, 0.05)
    lp = np.log(px.ffill()).to_numpy()
    trend = signal.filtfilt(b, a, lp, axis=0)
    return pd.DataFrame(lp - trend, index=px.index, columns=px.columns)


@case("X11", "B", "heldout", "mutant",
      note="ndimage.uniform_filter1d with origin=-(size//2): negative origin moves the window right, so row t averages r[t..t+8] (lead 8). Correct causal sign would be +(size-1)//2.")
def trailing_box_mean(px, size=9):
    r = np.log(px.ffill()).diff().fillna(0.0).to_numpy()
    sm = ndimage.uniform_filter1d(r, size=size, axis=0, origin=-(size // 2), mode="nearest")
    return pd.DataFrame(sm, index=px.index, columns=px.columns)


@case("X12", "B", "heldout", "mutant",
      note="average of a forward ewm and an ewm run on the reversed series; the reversed pass makes row t depend on every later row (exponentially decaying, halflife 5).")
def symmetric_ewm(px, hl=5):
    r = np.log(px).diff()
    fwd = r.ewm(halflife=hl, ignore_na=True).mean()
    bwd = r.iloc[::-1].ewm(halflife=hl, ignore_na=True).mean().iloc[::-1]
    return (fwd + bwd) / 2
