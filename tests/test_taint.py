import numpy as np
import pandas as pd
import pytest

from causalframe import taint
from tests.test_known_answer import CAUSAL, LEAKY, panel

GAPS = {"roll", "global_mean"}


@pytest.mark.parametrize("name", CAUSAL)
def test_causal_clean(name: str) -> None:
    rep = taint.audit(CAUSAL[name], panel(0))
    assert rep.status == "clean", rep


@pytest.mark.parametrize("name", [n for n in LEAKY if n not in GAPS])
def test_leaky_flagged(name: str) -> None:
    rep = taint.audit(LEAKY[name][0], panel(0))
    assert rep.status == "leak", rep


@pytest.mark.parametrize("name", ["lead1", "lead3", "lead7", "centered"])
def test_exact_lead(name: str) -> None:
    rep = taint.audit(LEAKY[name][0], panel(0))
    assert rep.max_lead == LEAKY[name][1]


@pytest.mark.parametrize("name", sorted(GAPS))
def test_numpy_escape_is_a_gap_not_clean(name: str) -> None:
    assert taint.audit(LEAKY[name][0], panel(0)).status == "gap"


def test_lagged_label_is_clean_despite_intermediate_future() -> None:
    def f(d: pd.DataFrame) -> pd.DataFrame:
        lbl = d.pct_change(5).shift(-5)
        return lbl.shift(6).ewm(span=10).mean()

    assert taint.audit(f, panel(0)).status == "clean"


def test_trace_reports_site_of_first_violation() -> None:
    rep = taint.audit(lambda d: d.shift(-2).rolling(3).mean(), panel(0), trace=True)
    assert rep.status == "leak" and rep.sites and rep.sites[0][0].endswith("test_taint.py")


def test_causal_array_roll_and_cumsum() -> None:
    a = taint.CausalArray(np.arange(6.0), np.arange(6.0))
    assert (np.roll(a, -1).tau > np.arange(6)).sum() == 5
    assert (np.cumsum(a).tau <= np.arange(6)).all()
    with pytest.raises(taint.TaintGap):
        np.sort(a)


def test_label_laundering_through_selection_is_a_gap() -> None:
    def f(d: pd.DataFrame) -> pd.DataFrame:
        miss = d.isna().sum()
        keep = miss[miss <= miss.median()].index
        return d[keep]

    assert taint.audit(f, panel(0)).status == "gap"


def test_method_arithmetic_with_series() -> None:
    assert taint.audit(lambda d: d.sub(d.mean(), axis=1), panel(0)).status == "leak"
    assert taint.audit(lambda d: d.sub(d.shift(1)), panel(0)).status == "clean"
