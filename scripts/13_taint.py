import argparse
import collections
import time
import warnings

import numpy as np
import pandas as pd

from benchmarks.registry import load_all, panel
from causalframe import taint
from causalframe.manifest import write_result
from causalframe.stats import wilson

warnings.simplefilter("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
t0 = time.time()

px = panel(args.seed)
rows = []
for c in [c for c in load_all() if c.split == args.split]:
    rep = taint.audit(c.fn, px)
    rows.append({"id": c.id, "cls": c.cls, "kind": c.kind, "status": rep.status, "gap": rep.gap, "lead": rep.max_lead, "seconds": rep.seconds})
mut = [r for r in rows if r["kind"] == "mutant"]
ctl = [r for r in rows if r["kind"] == "control"]
hits = sum(r["status"] == "leak" for r in mut)
fp = sum(r["status"] == "leak" for r in ctl)
m = {
    "n_mut": len(mut), "hits": hits, "recall": hits / len(mut), "recall_ci": list(wilson(hits, len(mut))),
    "gap_mut": sum(r["status"] == "gap" for r in mut), "clean_mut": sum(r["status"] == "clean" for r in mut),
    "n_ctl": len(ctl), "fp": fp, "gap_ctl": sum(r["status"] == "gap" for r in ctl), "clean_ctl": sum(r["status"] == "clean" for r in ctl),
    "silent_miss_mut": sum(r["status"] == "clean" for r in mut),
    "by_class": {k: {"hits": sum(r["status"] == "leak" for r in mut if r["cls"] == k), "gap": sum(r["status"] == "gap" for r in mut if r["cls"] == k), "n": sum(r["cls"] == k for r in mut)} for k in sorted({r["cls"] for r in mut})},
    "gap_reasons": collections.Counter((r["gap"] or "")[:60] for r in rows if r["status"] == "gap").most_common(25),
    "cases": rows,
}

def bench(fn, d, rep=20):
    best_p, best_t = 1e9, 1e9
    for _ in range(rep):
        a = time.perf_counter(); fn(d); best_p = min(best_p, time.perf_counter() - a)
    idx = d.index
    tau = pd.DataFrame(np.tile(np.arange(len(d), dtype=float)[:, None], (1, d.shape[1])), index=idx, columns=d.columns)
    taint._Ctx.index = idx
    cf = taint.CausalFrame(d, tau)
    for _ in range(rep):
        a = time.perf_counter(); fn(cf); best_t = min(best_t, time.perf_counter() - a)
    taint._Ctx.index = None
    return best_t / best_p

ops = {
    "shift": lambda d: d.shift(1), "pct_change": lambda d: d.pct_change(), "rolling_mean": lambda d: d.rolling(20).mean(),
    "rolling_std": lambda d: d.rolling(20).std(), "expanding_mean": lambda d: d.expanding().mean(), "cumsum": lambda d: d.cumsum(),
    "arith": lambda d: (d - d.shift(1)) / d.shift(1) * 2.0, "rank_axis1": lambda d: d.rank(axis=1), "ffill": lambda d: d.ffill(),
    "zscore_expanding": lambda d: (d - d.expanding().mean()) / d.expanding().std(), "ewm": lambda d: d.ewm(span=20).mean(),
}
over = {}
for name, shape in (("500x8", (500, 8)), ("5000x50", (5000, 50))):
    rng = np.random.default_rng(0)
    d = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, shape), axis=0)), index=pd.bdate_range("2000-01-01", periods=shape[0]))
    over[name] = {k: float(bench(f, d, 10 if shape[0] > 1000 else 20)) for k, f in ops.items()}
    over[name]["median"] = float(np.median(list(over[name].values())))
m["overhead"] = over
for k, v in m.items():
    if k not in ("cases",):
        print(k, v)
write_result(args.out, m, seeds=[args.seed], config={"split": args.split}, started=t0)
