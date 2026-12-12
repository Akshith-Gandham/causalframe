import argparse
import json

import pandas as pd
import yfinance as yf

from causalframe.manifest import file_sha256

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/raw")
ap.add_argument("--cache", default="../AlphaFactorResearch/data/sp500_close.parquet")
ap.add_argument("--out", default="data")
args = ap.parse_args()

norm = lambda s: str(s).replace(".", "-")
cur = pd.read_csv(f"{args.raw}/sp500_current_asof.csv")
chg = pd.read_csv(f"{args.raw}/sp500_changes.csv")
chg["d"] = pd.to_datetime(chg["Date"], format="mixed")
cached = set(pd.read_parquet(args.cache).columns)
need = ({norm(t) for t in cur.Symbol} | {norm(t) for t in chg[chg.d >= "2015-01-01"].Removed_Ticker.dropna()}) - cached
need = sorted(need)
print(len(need), "tickers to fetch", flush=True)
closes, vols, got = [], [], []
for i in range(0, len(need), 40):
    chunk = need[i:i + 40]
    raw = yf.download(chunk, start="2015-01-01", end="2024-12-31", auto_adjust=True, progress=False, threads=True)
    if raw.empty:
        continue
    c, v = raw["Close"], raw["Volume"]
    keep = [t for t in c.columns if c[t].notna().sum() > 20]
    closes.append(c[keep])
    vols.append(v[keep])
    got += keep
    print(i, len(keep), flush=True)
close = pd.concat(closes, axis=1)
vol = pd.concat(vols, axis=1)
close.to_parquet(f"{args.out}/extra_close.parquet")
vol.to_parquet(f"{args.out}/extra_volume.parquet")
json.dump({"requested": need, "got": sorted(got), "missing": sorted(set(need) - set(got)),
           "sha256_close": file_sha256(f"{args.out}/extra_close.parquet"),
           "cache_sha256": file_sha256(args.cache)}, open(f"{args.out}/extra_prices.manifest.json", "w"), indent=1)
print(len(got), "fetched,", len(need) - len(got), "missing")
