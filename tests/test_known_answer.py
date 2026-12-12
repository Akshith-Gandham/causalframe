import numpy as np
import pandas as pd
import pytest

from causalframe import audit


def panel(seed: int, n: int = 300, m: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, m)), axis=0))
    return pd.DataFrame(px, index=idx, columns=[f"a{i}" for i in range(m)])


CAUSAL = {
    "pct_change": lambda d: d.pct_change(),
    "rolling_mean": lambda d: d.rolling(10).mean(),
    "expanding_z": lambda d: (d - d.expanding().mean()) / d.expanding().std(),
    "lag1": lambda d: d.shift(1),
    "cumsum": lambda d: d.cumsum(),
    "ewm": lambda d: d.ewm(span=20).mean(),
    "ffill": lambda d: d.ffill(),
    "xs_rank": lambda d: d.rank(axis=1),
    "ret_over_vol": lambda d: d.pct_change() / d.pct_change().rolling(20).std(),
}

LEAKY = {
    "lead1": (lambda d: d.shift(-1), 1),
    "lead3": (lambda d: d.shift(-3), 3),
    "lead7": (lambda d: d.pct_change(-7), 7),
    "bfill": (lambda d: d.mask(pd.DataFrame(np.tile((np.arange(len(d)) % 5 == 0)[:, None], (1, d.shape[1])), index=d.index, columns=d.columns)).bfill(), None),
    "centered": (lambda d: d.rolling(5, center=True).mean(), 2),
    "roll": (lambda d: pd.DataFrame(np.roll(d.to_numpy(), -2, axis=0), index=d.index), 2),
    "global_z": (lambda d: (d - d.mean()) / d.std(), None),
    "global_mean": (lambda d: d - d.to_numpy().mean(), None),
    "rev_cumsum": (lambda d: d[::-1].cumsum()[::-1], None),
}


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("name", CAUSAL)
def test_causal_not_flagged(name: str, seed: int) -> None:
    rep = audit(CAUSAL[name], panel(seed), seed=seed)
    assert not rep.leaked and not rep.errors


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("name", LEAKY)
def test_leaky_flagged(name: str, seed: int) -> None:
    fn, _ = LEAKY[name]
    rep = audit(fn, panel(seed), seed=seed, k=40 if name == "bfill" else 8)
    assert rep.leaked and not rep.errors


@pytest.mark.parametrize("name", ["lead1", "lead3", "lead7", "centered", "roll"])
def test_lead_localized_exactly(name: str) -> None:
    fn, lead = LEAKY[name]
    rep = audit(fn, panel(3), seed=3)
    assert rep.leaked
    assert rep.leaks[0].lead == lead


def test_nondeterministic_is_not_a_leak() -> None:
    rng = np.random.default_rng(0)
    rep = audit(lambda d: d * rng.random(), panel(0))
    assert rep.nondeterministic and not rep.leaked


def test_float_noise_is_not_a_leak() -> None:
    def f(d: pd.DataFrame) -> pd.DataFrame:
        return d.rolling(30).apply(lambda x: float(np.sum(x[::-1])), raw=True)

    assert not audit(f, panel(1)).leaked


def test_sparse_trigger_missed_without_gap_probe() -> None:
    fn, _ = LEAKY["bfill"]
    base = ("nan", "shock", "permute")
    hits = sum(audit(fn, panel(s), seed=s, k=8, probes=base).leaked for s in range(40))
    assert 0.6 < hits / 40 < 1.0


def test_gap_probe_catches_sparse_trigger() -> None:
    fn, _ = LEAKY["bfill"]
    assert all(audit(fn, panel(s), seed=s, k=8).leaked for s in range(40))
