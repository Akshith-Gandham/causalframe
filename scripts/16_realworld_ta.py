import argparse
import importlib
import inspect
import sys
import time
import warnings

import numpy as np
import pandas as pd

from causalframe.canary import audit
from causalframe.manifest import write_result

warnings.simplefilter("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--out", required=True)
args = ap.parse_args()
t0 = time.time()
sys.path.insert(0, "data/realworld/ta")

frames = {t: pd.read_csv(f"data/realworld/{t}.csv", index_col=0, parse_dates=True).iloc[:800] for t in ["SPY", "AAPL"]}

import ta
cols = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
funcs = []
for mod in ["trend", "momentum", "volatility", "volume", "others"]:
    m = importlib.import_module(f"ta.{mod}")
    for name, f in inspect.getmembers(m, inspect.isfunction):
        if f.__module__ != m.__name__ or name.startswith("_"):
            continue
        sig = inspect.signature(f)
        if not all(p in cols or p in sig.parameters and sig.parameters[p].default is not inspect._empty for p in sig.parameters):
            continue
        funcs.append((f"ta.{mod}.{name}", f, sig))


def make(f, sig, extra):
    def run(df):
        kw = {p: df[cols[p]] for p in sig.parameters if p in cols}
        kw.update(extra)
        out = f(**kw)
        return out.to_frame() if isinstance(out, pd.Series) else out
    return run


variants = []
for name, f, sig in funcs:
    variants.append((name, "default", make(f, sig, {})))
    if "fillna" in sig.parameters:
        variants.append((name, "fillna=True", make(f, sig, {"fillna": True})))
    if "visual" in sig.parameters:
        variants.append((name, "visual=True", make(f, sig, {"visual": True})))
variants.append(("ta.add_all_ta_features", "default", lambda df: ta.add_all_ta_features(df.copy(), open="Open", high="High", low="Low", close="Close", volume="Volume").iloc[:, 5:]))
variants.append(("ta.add_all_ta_features", "fillna=True", lambda df: ta.add_all_ta_features(df.copy(), open="Open", high="High", low="Low", close="Close", volume="Volume", fillna=True).iloc[:, 5:]))

rows = []
for name, opt, fn in variants:
    row = {"func": name, "option": opt, "frames": {}}
    for t, df in frames.items():
        hits, errs, nd, lead, first = 0, [], False, [], None
        for s in range(args.seeds):
            rep = audit(fn, df, seed=s)
            nd = nd or rep.nondeterministic
            errs += rep.errors[:1]
            if rep.leaked:
                hits += 1
                lead += [x.lead for x in rep.leaks if x.lead is not None]
                first = first or [(x.probe, x.cut, x.earliest_row, x.lead) for x in rep.leaks][0]
        row["frames"][t] = {"hits": hits, "seeds": args.seeds, "max_lead": max(lead) if lead else None, "first": first, "nondet": nd, "error": errs[0] if errs else None}
    rows.append(row)
    flag = [t for t, v in row["frames"].items() if v["hits"]]
    print(name, opt, "FLAG " + ",".join(flag) if flag else "clean", flush=True)

flagged = [r for r in rows if any(v["hits"] for t, v in r["frames"].items())]
m = {"n_variants": len(rows), "n_funcs": len({r["func"] for r in rows}), "n_flagged": len(flagged),
     "flagged": [(r["func"], r["option"]) for r in flagged],
     "n_errored": sum(1 for r in rows if all(v["error"] for v in r["frames"].values())),
     "rows": rows}
write_result(args.out, m, seeds=range(args.seeds), data_files=["data/realworld/SPY.csv", "data/realworld/AAPL.csv"], config={"ta_sha": "see data/realworld/ta HEAD"}, started=t0)
print(m["n_variants"], m["n_funcs"], m["n_flagged"], m["n_errored"])
