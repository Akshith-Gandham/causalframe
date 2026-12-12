import sys

import numpy as np

from causalframe.manifest import write_result

sys.argv = ["x", "--out", "x"]
exec(open("scripts/17_realworld_qt.py").read().split("frames = {t: raw")[0])


def gen(df, lb, bs):
    return ss["signal_generation"](df.reset_index(), ss["shooting_star"], lower_bound=lb, body_size=bs)


res = {}
for t in ["SPY", "AAPL"]:
    df = raw(t)
    d = {}
    for name, lb, bs in [("default", 0.2, 0.5), ("relaxed", 5.0, 20.0)]:
        b = gen(df, lb, bs)
        ent = np.flatnonzero((b.signals == -1).to_numpy())
        removed = 0
        for i in ent[:20]:
            d2 = df.copy()
            col = d2.columns.get_loc("High")
            d2.iloc[i + 1, col] = d2.iloc[i, col] * 1.5
            removed += int(gen(d2, lb, bs).signals.iloc[i] != -1)
        d[name] = {"entries": len(ent), "tested": int(min(20, len(ent))), "removed_by_changing_only_next_day_high": removed}
    res[t] = d
print(res)
write_result("results/shooting_star_repro.json", {"cases": res}, data_files=["data/realworld/SPY.csv", "data/realworld/AAPL.csv"])
