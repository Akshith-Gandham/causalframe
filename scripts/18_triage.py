import argparse
import json
import re
import sys
import warnings

import numpy as np
import pandas as pd

from causalframe.manifest import write_result

warnings.simplefilter("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["ta", "qt"], required=True)
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
res = json.load(open(args.src))["metrics"]

if args.mode == "ta":
    ns = {}
    src = open("scripts/16_realworld_ta.py").read()
    src = src.split("rows = []")[0].replace("args = ap.parse_args()", "args = ap.parse_args(['--out','x'])")
    sys.argv = ["x", "--out", "x"]
    exec(src, ns)
    table = {(n, o): fn for n, o, fn in ns["variants"]}
    flagged = [(r["func"], r["option"]) for r in res["rows"] if any(v["hits"] for v in r["frames"].values())]
else:
    ns = {}
    src = open("scripts/17_realworld_qt.py").read().split("frames = {t: raw")[0]
    sys.argv = ["x", "--out", "x"]
    exec(src, ns)
    table = {(n, ""): fn for n, fn in ns["cases"]}
    flagged = [(n, "") for n in res["flagged"]]

raw = ns["pd"].read_csv("data/realworld/SPY.csv", index_col=0, parse_dates=True)
raw.index.name = "Date"
raw["Adj Close"] = raw["Close"]
df = raw[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].iloc[:800] if args.mode == "ta" else raw[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].iloc[:600]
if args.mode == "ta":
    df = df[["Open", "High", "Low", "Close", "Volume"]]
n = len(df)
out = []
for key in flagged:
    fn = table[key]
    base = np.asarray(fn(df), dtype=float).reshape(n, -1)
    d2 = df.copy()
    d2.iloc[-1, :] = d2.iloc[-1, :] * 1e3 + 1e9
    pert = np.asarray(fn(d2), dtype=float).reshape(n, -1)
    ch = ~np.isclose(base[:-1], pert[:-1], rtol=1e-9, atol=1e-12, equal_nan=True)
    rows = np.flatnonzero(ch.any(axis=1))
    cols = np.flatnonzero(ch.any(axis=0))
    out.append({"func": key[0], "option": key[1], "last_row_changes_earlier_rows": int(len(rows)), "earliest_changed_row": int(rows[0]) if len(rows) else None,
                "latest_changed_row": int(rows[-1]) if len(rows) else None, "n_rows": n, "changed_cols": [int(c) for c in cols][:12]})
    print(key, out[-1]["last_row_changes_earlier_rows"], out[-1]["earliest_changed_row"], out[-1]["latest_changed_row"], flush=True)
write_result(args.out, {"mode": args.mode, "cases": out}, data_files=["data/realworld/SPY.csv"])
