import argparse
import hashlib
import json
from io import StringIO

import pandas as pd
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/raw")
ap.add_argument("--asof", default="2025-01-15T00:00:00Z")
args = ap.parse_args()

H = {"User-Agent": "causalframe-research/0.1 (offline research script)"}
API = "https://en.wikipedia.org/w/api.php"
TITLE = "List of S&P 500 companies"
r = requests.get(API, params={"action": "query", "prop": "revisions", "titles": TITLE, "rvlimit": 1,
                              "rvdir": "older", "rvstart": args.asof, "rvprop": "ids|timestamp", "format": "json"},
                 headers=H, timeout=30).json()
rev = list(r["query"]["pages"].values())[0]["revisions"][0]
p = requests.get(API, params={"action": "parse", "oldid": rev["revid"], "prop": "text", "format": "json"},
                 headers=H, timeout=60).json()
html = p["parse"]["text"]["*"]
sha = hashlib.sha256(html.encode()).hexdigest()
with open(f"{args.out}/sp500_wikipedia_rev.html", "w", encoding="utf-8") as f:
    f.write(html)
tabs = pd.read_html(StringIO(html))
cur = tabs[0]
chg = next(t for t in tabs if any("Added" in str(c) for c in t.columns))
chg.columns = ["_".join(dict.fromkeys(str(x) for x in c)) if isinstance(c, tuple) else str(c) for c in chg.columns]
cur.to_csv(f"{args.out}/sp500_current_asof.csv", index=False)
chg.to_csv(f"{args.out}/sp500_changes.csv", index=False)
json.dump({"title": TITLE, "revid": rev["revid"], "timestamp": rev["timestamp"], "sha256": sha,
           "n_current": len(cur), "n_changes": len(chg)}, open(f"{args.out}/sp500_wikipedia_rev.manifest.json", "w"), indent=1)
print(rev, sha[:12], len(cur), len(chg))
print(chg.columns.tolist())
print(chg.head(5).to_string())
print(chg.tail(3).to_string())
