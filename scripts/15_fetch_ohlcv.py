import json
import hashlib
import yfinance as yf

out = {}
for t in ["SPY", "AAPL"]:
    d = yf.download(t, start="2015-01-01", end="2025-01-01", auto_adjust=False, progress=False)
    d.columns = [c[0] for c in d.columns]
    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
    p = f"data/realworld/{t}.csv"
    d.to_csv(p)
    out[t] = {"rows": len(d), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
json.dump(out, open("data/realworld/ohlcv.manifest.json", "w"), indent=1)
print(out)
