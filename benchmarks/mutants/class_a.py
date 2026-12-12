import numpy as np
import pandas as pd

from benchmarks.mutants.helpers import lead_array, mom, next_ret, xrank
from benchmarks.registry import case


@case("A01", "A", "dev")
def a01(px):
    return xrank(mom(px, 20) + px.pct_change(fill_method=None).shift(-2))


@case("A02", "A", "dev")
def a02(px):
    s = px.pct_change(10, fill_method=None).rolling(5).mean()
    return xrank(s.shift(-1))


@case("A03", "A", "dev")
def a03(px):
    r = px.pct_change(fill_method=None).to_numpy()
    return xrank(pd.DataFrame(np.roll(r, -1, axis=0), index=px.index, columns=px.columns))


@case("A04", "A", "test")
def a04(px):
    return xrank(mom(px, 20)) + px.shift(-1) / px - 1


@case("A05", "A", "test")
def a05(px):
    return xrank(mom(px, 10) + next_ret(px, 5))


@case("A06", "A", "test")
def a06(px):
    k = 2
    r = px.pct_change(fill_method=None).to_numpy()
    return pd.DataFrame(np.roll(r, -k, axis=0), index=px.index, columns=px.columns)


@case("A07", "A", "test")
def a07(px):
    r = np.log(px).diff().to_numpy()
    out = lead_array(r, 1)
    return pd.DataFrame(out, index=px.index, columns=px.columns).rolling(3).mean()


@case("A08", "A", "test")
def a08(px):
    rows = [px.iloc[min(i + 1, len(px) - 1)] / px.iloc[i] - 1 for i in range(len(px))]
    return xrank(pd.DataFrame(rows, index=px.index))


@case("A09", "A", "test")
def a09(px):
    s = px.pct_change(5, fill_method=None).shift(freq="-1B")
    return s.reindex(px.index)


@case("A10", "A", "test")
def a10(px):
    h = int(np.sign(-1)) * 3
    return xrank(mom(px, 20)).shift(h)


@case("A11", "A", "test")
def a11(px):
    r = px.pct_change(fill_method=None)
    sig = r.ewm(span=10).mean()
    idx = np.minimum(np.arange(len(px)) + 2, len(px) - 1)
    return pd.DataFrame(sig.to_numpy()[idx], index=px.index, columns=px.columns)
