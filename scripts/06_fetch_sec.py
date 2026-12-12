import hashlib
import json
import os
import sys
import time

import pandas as pd
import requests

ua = os.environ.get("SEC_USER_AGENT")
if not ua:
    sys.exit("set SEC_USER_AGENT")
H = {"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}
OUT = "data/sec"
os.makedirs(OUT, exist_ok=True)
MIN_GAP = 0.2
last = [0.0]


def get(url):
    wait = MIN_GAP - (time.time() - last[0])
    if wait > 0:
        time.sleep(wait)
    last[0] = time.time()
    r = requests.get(url, headers=H, timeout=60)
    return r


norm = lambda s: str(s).replace(".", "-")
cur = pd.read_csv("data/raw/sp500_current_asof.csv")
cik = {norm(s): int(c) for s, c in zip(cur.Symbol, cur.CIK)}
tk = f"{OUT}/company_tickers.json"
if not os.path.exists(tk):
    with open(tk, "wb") as f:
        f.write(get("https://www.sec.gov/files/company_tickers.json").content)
for v in json.load(open(tk)).values():
    cik.setdefault(norm(v["ticker"]), int(v["cik_str"]))

cached = list(pd.read_parquet("../AlphaFactorResearch/data/sp500_close.parquet").columns)
extra = list(pd.read_parquet("data/extra_close.parquet").columns)
tickers = sorted(set(cached) | set(extra))
concepts = [("NetIncomeLoss", "us-gaap"), ("WeightedAverageNumberOfDilutedSharesOutstanding", "us-gaap")]
manifest = {}
miss = []
for i, t in enumerate(tickers):
    if t not in cik:
        miss.append(t)
        continue
    for tag, tax in concepts:
        path = f"{OUT}/{t}__{tag}.json"
        if os.path.exists(path):
            manifest[f"{t}__{tag}"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
            continue
        r = get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik[t]:010d}/{tax}/{tag}.json")
        if r.status_code == 200:
            with open(path, "wb") as f:
                f.write(r.content)
            manifest[f"{t}__{tag}"] = hashlib.sha256(r.content).hexdigest()
        elif r.status_code != 404:
            print("status", r.status_code, t, tag, flush=True)
    if i % 50 == 0:
        print(i, len(tickers), flush=True)
json.dump({"cik_missing": miss, "files_sha256": manifest}, open(f"{OUT}/manifest.json", "w"), indent=1)
print("done", len(manifest), "files;", len(miss), "tickers without CIK")
