import json

import pandas as pd
import yfinance as yf

norm = lambda s: str(s).replace(".", "-")
cur = pd.read_csv("data/raw/sp500_current_asof.csv")
gics = {norm(s): g for s, g in zip(cur.Symbol, cur["GICS Sector"])}
cached = list(pd.read_parquet("../AlphaFactorResearch/data/sp500_close.parquet").columns)
extra = list(pd.read_parquet("data/extra_close.parquet").columns)
need = sorted(t for t in set(cached) | set(extra) if t not in gics)
yahoo = {"Technology": "Information Technology", "Financial Services": "Financials", "Healthcare": "Health Care",
         "Consumer Cyclical": "Consumer Discretionary", "Consumer Defensive": "Consumer Staples",
         "Basic Materials": "Materials"}
src = {}
for t in need:
    try:
        s = yf.Ticker(t).info.get("sector")
    except Exception:
        s = None
    if s:
        gics[t] = yahoo.get(s, s)
        src[t] = "yahoo"
    else:
        src[t] = "missing"
print(len(need), "needed;", sum(v == "yahoo" for v in src.values()), "from yahoo;", [t for t, v in src.items() if v == "missing"])
json.dump({"sector": gics, "source_for_non_gics": src}, open("data/sectors.json", "w"), indent=1)
