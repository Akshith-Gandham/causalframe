"""Cross-validation splitter audit: flag train/test label-window overlap."""

from __future__ import annotations

from typing import Any

import numpy as np


def check_splitter(splitter: Any, n: int, horizon: int) -> list[str]:
    """Return problems found when labels span `horizon` bars forward.

    A train row t and a test row s leak if their label windows [t, t+horizon] and
    [s, s+horizon] overlap, i.e. |t - s| <= horizon.
    """
    problems: list[str] = []
    idx = np.arange(n)
    for k, (tr, te) in enumerate(splitter.split(idx)):
        if len(tr) == 0 or len(te) == 0:
            continue
        lo = np.searchsorted(np.sort(tr), te - horizon, side="left")
        hi = np.searchsorted(np.sort(tr), te + horizon, side="right")
        if (hi > lo).any():
            problems.append(f"fold {k}: train rows within {horizon} bars of test rows")
    return problems
