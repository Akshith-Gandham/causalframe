import argparse
import ast
import copy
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
ROOT = "data/realworld/quant-trading/"


def load(fname, **glob):
    tree = ast.parse(open(ROOT + fname, encoding="utf-8").read())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name != "main"]
    ns = {"np": np, "pd": pd, "copy": copy, **glob}
    exec(compile(ast.Module(body=keep, type_ignores=[]), fname, "exec"), ns)
    return ns


def raw(t):
    d = pd.read_csv(f"data/realworld/{t}.csv", index_col=0, parse_dates=True)
    d.index.name = "Date"
    d["Adj Close"] = d["Close"]
    return d[["Open", "High", "Low", "Close", "Adj Close", "Volume"]]


def numeric(o, like):
    o = pd.DataFrame(o)
    o = o.select_dtypes("number")
    if len(o) != len(like):
        o = o.reindex(range(len(like))) if o.index.equals(pd.RangeIndex(len(o))) is False and False else o
    return o


def pad(o, df):
    o = o.select_dtypes("number")
    if len(o) == len(df):
        return o
    return o.set_axis(df.index[len(df) - len(o):]).reindex(df.index)


macd = load("MACD Oscillator backtest.py", ma1=10, ma2=21)
ao = load("Awesome Oscillator backtest.py")
ps = load("Parabolic SAR backtest.py")
rsi = load("RSI Pattern Recognition backtest.py")
ha = load("Heikin-Ashi backtest.py")
ss = load("Shooting Star backtest.py")
bb = load("Bollinger Bands Pattern Recognition backtest.py")


def f_macd(df):
    return pad(macd["signal_generation"](df.copy(), macd["macd"]), df)


def f_ao_macd(df):
    return pad(ao["signal_generation"](df.copy(), ao["ewmacd"], 5, 34), df)


def f_ao(df):
    s = ao["signal_generation"](df.copy(), ao["ewmacd"], 5, 34)
    return pad(ao["awesome_signal_generation"](s, ao["awesome_ma"]), df)


def f_psar(df):
    d = df.drop(columns=["Adj Close", "Volume"]).reset_index()
    o = ps["signal_generation"](d, ps["parabolic_sar"])
    return pad(o, d).set_axis(df.index)


def f_rsi(df):
    return pad(rsi["signal_generation"](df.copy(), rsi["rsi"], n=14), df)


def f_ha(df):
    o = ha["signal_generation"](df.copy(), ha["heikin_ashi"], 3)
    return pad(o, df)


def f_ss(df):
    d = df.reset_index()
    return pad(ss["signal_generation"](d, ss["shooting_star"]), d).set_axis(df.index)


def f_bb(df):
    d = df.rename(columns={"Close": "price"})[["price"]].copy()
    return pad(bb["signal_generation"](d, bb["bollinger_bands"]), d)


cases = [("MACD Oscillator", f_macd), ("Awesome Oscillator (MACD part)", f_ao_macd), ("Awesome Oscillator (full)", f_ao),
         ("Parabolic SAR", f_psar), ("RSI", f_rsi), ("Heikin-Ashi", f_ha), ("Shooting Star", f_ss), ("Bollinger W pattern", f_bb)]

frames = {t: raw(t) for t in ["SPY", "AAPL"]}
frames = {t: d.iloc[:600] for t, d in frames.items()}
rows = []
for name, fn in cases:
    row = {"func": name, "frames": {}}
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
    print(name, {t: (v["hits"], v["max_lead"], v["nondet"], v["error"]) for t, v in row["frames"].items()}, flush=True)

m = {"n": len(rows), "flagged": [r["func"] for r in rows if any(v["hits"] for v in r["frames"].values())], "rows": rows}
write_result(args.out, m, seeds=range(args.seeds), data_files=["data/realworld/SPY.csv", "data/realworld/AAPL.csv"], started=t0)
print(m["flagged"])
