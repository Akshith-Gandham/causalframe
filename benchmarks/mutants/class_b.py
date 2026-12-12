import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import savgol_filter

from benchmarks.mutants.helpers import mom, sma, xrank
from benchmarks.registry import case


@case("B01", "B", "dev")
def b01(px):
    return xrank(mom(px.bfill(), 20))


@case("B02", "B", "dev")
def b02(px):
    return px.pct_change(fill_method=None).rolling(7, center=True).std()


@case("B03", "B", "dev")
def b03(px):
    return mom(px.interpolate(limit_direction="both"), 10)


@case("B04", "B", "test")
def b04(px):
    return xrank(sma(px.bfill(), 20) / px.ffill() - 1)


@case("B05", "B", "test")
def b05(px):
    return px.rolling(11, center=True).mean() / px - 1


@case("B06", "B", "test")
def b06(px):
    f = px.ffill().to_numpy()
    return pd.DataFrame(uniform_filter1d(f, size=9, axis=0), index=px.index, columns=px.columns)


@case("B07", "B", "test")
def b07(px):
    f = px.ffill().bfill().to_numpy()
    return pd.DataFrame(savgol_filter(f, 11, 2, axis=0), index=px.index, columns=px.columns)


@case("B08", "B", "test")
def b08(px):
    k = np.ones(5) / 5
    f = px.ffill().bfill().to_numpy()
    out = np.column_stack([np.convolve(f[:, j], k, mode="same") for j in range(f.shape[1])])
    return pd.DataFrame(out, index=px.index, columns=px.columns)


@case("B09", "B", "test")
def b09(px):
    r = px.pct_change(fill_method=None)
    return r[::-1].ewm(span=10).mean()[::-1]


@case("B10", "B", "test")
def b10(px):
    return px.interpolate(method="linear").pct_change(5, fill_method=None)
