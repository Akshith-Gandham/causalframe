import inspect
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

CASES: list["Case"] = []


@dataclass
class Case:
    id: str
    cls: str
    split: str
    kind: str
    fn: Callable[[pd.DataFrame], Any]
    path: str
    func: str
    cv: tuple[Callable[[], Any], int] | None = None
    note: str = ""
    extra: dict = field(default_factory=dict)


def case(id, cls, split, kind="mutant", cv=None, note=""):
    def deco(fn):
        CASES.append(Case(id, cls, split, kind, fn, inspect.getsourcefile(fn), fn.__name__, cv, note))
        return fn

    return deco


def panel(seed, n=500, m=8, nan_rate=0.02):
    rng = np.random.default_rng(seed)
    vol = 0.01 * np.exp(0.5 * np.cumsum(rng.normal(0, 0.05, (n, 1)), axis=0))
    mkt = rng.normal(0, 0.008, (n, 1))
    r = mkt + vol * rng.normal(0, 1, (n, m)) + 0.0003
    px = 100 * np.exp(np.cumsum(r, axis=0))
    df = pd.DataFrame(px, index=pd.bdate_range("2018-01-01", periods=n), columns=[f"a{i}" for i in range(m)])
    mask = rng.random((n, m)) < nan_rate
    mask[:40] = False
    return df.mask(mask)


def load_all():
    from benchmarks.controls import clean  # noqa: F401
    from benchmarks.mutants import class_a, class_b, class_c, class_d, class_e, class_f, class_g  # noqa: F401

    from benchmarks.heldout import cls_a, cls_b, cls_c, cls_d, cls_e, cls_f, cls_g, cls_h, controls  # noqa: F401

    return CASES
