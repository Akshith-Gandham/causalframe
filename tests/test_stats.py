import numpy as np

from causalframe.stats import circular_block_bootstrap, wilson


def test_wilson_known_values() -> None:
    lo, hi = wilson(50, 50)
    assert abs(lo - 0.9287) < 1e-3 and hi > 0.999999
    lo, hi = wilson(0, 15)
    assert lo == 0.0 and abs(hi - 0.2039) < 1e-3
    lo, hi = wilson(47, 50)
    assert abs(lo - 0.8378) < 1e-3


def test_bootstrap_covers_mean() -> None:
    x = np.random.default_rng(0).normal(1.0, 1.0, 400)
    p, lo, hi = circular_block_bootstrap(x, lambda a: float(a.mean()), block=10, b=500)
    assert lo < 1.0 < hi and lo < p < hi
