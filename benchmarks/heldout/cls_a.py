import numpy as np
import pandas as pd

from benchmarks.registry import case


@case("X01", "A", "heldout", "mutant",
      note="FIR of returns with taps fetched at idx - len(w) + j + 2 = idx + j - 1; tap j=2 reads lr[t+1], so row t reads px row t+1 (lead 1).")
def fir_momentum(px):
    w = np.array([0.5, 0.3, 0.2])
    lr = np.log(px.ffill()).diff().to_numpy()
    n = len(lr)
    idx = np.arange(n)
    out = np.zeros_like(lr)
    for j, wj in enumerate(w):
        src = np.clip(idx - len(w) + j + 2, 0, n - 1)
        out += wj * lr[src]
    out[: len(w)] = np.nan
    return pd.DataFrame(out, index=px.index, columns=px.columns)


@case("X02", "A", "heldout", "mutant",
      note="two-bar return a[2:]/a[:-2] stacked with the NaN padding at the end instead of the start; row t = px[t+2]/px[t]-1 (lead 2).")
def two_bar_return(px):
    a = px.ffill().to_numpy()
    r = a[2:] / a[:-2] - 1.0
    pad = np.full((2, a.shape[1]), np.nan)
    gap_up = np.vstack([r, pad])
    return pd.DataFrame(gap_up, index=px.index, columns=px.columns)


@case("X03", "A", "heldout", "mutant",
      note="long-format self-merge where the 'previous close' table has its date moved back 5 BDays (should be forward); row t = log(px[t]/px[t+5]) (lead 5).")
def merged_weekly_change(px):
    long = px.reset_index(names="date").melt(id_vars="date", var_name="asset", value_name="close")
    prev = long.rename(columns={"close": "prev_close"})
    prev["date"] = prev["date"] - pd.offsets.BDay(5)
    m = long.merge(prev, on=["date", "asset"], how="left")
    m["chg"] = np.log(m["close"] / m["prev_close"])
    wide = m.pivot(index="date", columns="asset", values="chg")
    return wide.reindex(index=px.index, columns=px.columns)


@case("X04", "A", "heldout", "mutant",
      note="np.roll by n - lookback is a roll by -lookback; row t (t < n-10) = lp[t] - lp[t+10] (lead 10); last 10 rows wrap to the start; the code NaNs the wrong (first) rows.")
def rolled_reversal(px, lookback=10):
    lp = np.log(px.ffill().to_numpy())
    n = lp.shape[0]
    past = np.roll(lp, n - lookback, axis=0)
    rev = lp - past
    rev[:lookback] = np.nan
    return pd.DataFrame(rev, index=px.index, columns=px.columns)


@case("X05", "A", "heldout", "mutant",
      note="shift(1, freq=DateOffset(days=-3)) relabels each row 3 calendar days EARLIER; ffill reindex then gives row t the value of the latest bday <= t+3 days (lead 1-3 rows). Output lp[t] - lp[t+k].")
def calendar_lag(px):
    lp = np.log(px)
    lagged = lp.shift(1, freq=pd.DateOffset(days=-3))
    lagged = lagged.reindex(px.index, method="ffill")
    return lp - lagged


@case("X06", "A", "heldout", "mutant",
      note="loop window a[i-w+1 : i+2] includes row i+1; stochastic-oscillator style range position reads the next row's min/max (lead 1).")
def trailing_range_position(px, w=15):
    a = px.to_numpy()
    n = len(a)
    out = np.full(a.shape, np.nan)
    for i in range(w, n):
        win = a[i - w + 1 : i + 2]
        lo = np.nanmin(win, axis=0)
        hi = np.nanmax(win, axis=0)
        out[i] = (a[i] - lo) / (hi - lo)
    return out
