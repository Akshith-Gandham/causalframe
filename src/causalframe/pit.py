"""Approximate point-in-time index membership from a current list and a change log."""

from __future__ import annotations

import pandas as pd


def reconstruct_membership(
    current: set[str],
    changes: pd.DataFrame,
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Boolean (dates x tickers) membership, rewinding `changes` from the `current` set.

    `changes` needs columns `d` (effective date), `added`, `removed` (ticker or NaN). A change
    effective on day d means the added ticker is a member from d and the removed one through d-1.
    Ticker renames and symbol reuse are not handled.
    """
    ev = changes.sort_values("d", ascending=False)
    events: list[tuple[pd.Timestamp, object, object]] = list(
        zip(ev["d"], ev["added"], ev["removed"], strict=True)
    )
    members = set(current)
    universe = set(current) | {x for _, a, r in events for x in (a, r) if isinstance(x, str)}
    cols = sorted(universe)
    out = pd.DataFrame(False, index=dates, columns=cols)
    i = 0
    for t in sorted(dates, reverse=True):
        while i < len(events) and events[i][0] > t:
            _, a, r = events[i]
            if isinstance(a, str):
                members.discard(a)
            if isinstance(r, str):
                members.add(r)
            i += 1
        out.loc[t, sorted(members)] = True
    return out
