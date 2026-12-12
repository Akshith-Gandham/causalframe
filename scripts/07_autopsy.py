import argparse
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

from causalframe.manifest import file_sha256, write_result
from causalframe.pit import reconstruct_membership

warnings.simplefilter("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="../alpha-factor-research")
ap.add_argument("--cache", default="../AlphaFactorResearch/data")
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--block", type=int, default=21)
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()

sys.path.insert(0, args.repo)
import src.portfolio as P  # noqa: E402
import src.risk as R  # noqa: E402
import src.signals as S  # noqa: E402
import src.utils as U  # noqa: E402
from src.evaluation import information_coefficient  # noqa: E402

RF, TD = 0.05, 252
norm = lambda s: str(s).replace(".", "-")
t0 = time.time()

_rank, _win = U.cross_section_rank, U.winsorize
MASK = {"m": None}


def _gate(df):
    m = MASK["m"]
    return df if m is None else df.where(m.reindex(index=df.index, columns=df.columns, fill_value=False))


def mrank(df):
    return _rank(_gate(df))


def mwin(df):
    return _win(_gate(df))


for mod in (S, R, P):
    mod.cross_section_rank = mrank
S.winsorize = mwin

close0 = pd.read_parquet(f"{args.cache}/sp500_close.parquet")
vol0 = pd.read_parquet(f"{args.cache}/sp500_volume.parquet")
closeX = pd.read_parquet("data/extra_close.parquet").reindex(close0.index).ffill(limit=5)
volX = pd.read_parquet("data/extra_volume.parquet").reindex(close0.index).ffill(limit=5)
sect = json.load(open("data/sectors.json"))["sector"]
dates = close0.index

cur = pd.read_csv("data/raw/sp500_current_asof.csv")
chg = pd.read_csv("data/raw/sp500_changes.csv")
chg["d"] = pd.to_datetime(chg["Date"], format="mixed")
chg = chg.rename(columns={"Added_Ticker": "added", "Removed_Ticker": "removed"})
for c in ("added", "removed"):
    chg[c] = chg[c].map(lambda x: norm(x) if isinstance(x, str) else x)
mem = reconstruct_membership({norm(t) for t in cur.Symbol}, chg[["d", "added", "removed"]], dates)


def pipeline(close, volume, mask, sector_map):
    MASK["m"] = mask
    cols = list(close.columns)
    returns = close.pct_change()
    mkt = (returns.where(mask) if mask is not None else returns).mean(axis=1)
    fwd = returns.shift(-5).rolling(5).sum()
    raw = {
        "Momentum 12-1": S.momentum_12_1(close),
        "Reversal 1m": S.reversal_1m(close),
        "Low Volatility": S.low_volatility(returns),
        "Vol-Adj Momentum": S.volume_weighted_momentum(close, volume),
        "Residual Momentum": S.residual_momentum(returns, mkt),
    }
    sm = {t: s for t, s in sector_map.items() if t in cols}
    sig = {k: R.sector_neutralize(v, sm) for k, v in raw.items()}
    ic = {k: information_coefficient(v, fwd) for k, v in sig.items()}
    return {"returns": returns, "fwd": fwd, "signals": sig, "ic": ic, "mask": mask}


def combine_ic(sig, ic, mode, lag=1, window=63, minp=10):
    keys = list(sig)
    idx, cols = sig[keys[0]].index, sig[keys[0]].columns
    if mode == "full":
        w = np.array([max(float(ic[k].mean()), 0.0) for k in keys])
        w = w / w.sum() if w.sum() > 0 else np.full(len(keys), 1 / len(keys))
        comb = sum(wk * sig[k].fillna(0.0).to_numpy() for wk, k in zip(w, keys))
        return P.cross_section_rank(pd.DataFrame(comb, index=idx, columns=cols))
    w_arr = np.stack([ic[k].reindex(idx).shift(lag).rolling(window, min_periods=minp).mean().clip(lower=0).fillna(0.0).to_numpy() for k in keys])
    s = w_arr.sum(axis=0)
    has = s > 0
    w_arr[:, has] /= s[has]
    s_arr = np.stack([sig[k].to_numpy() for k in keys])
    comb = np.nansum(w_arr[:, :, None] * s_arr, axis=0)
    if (~has).any():
        comb[~has] = np.nanmean(s_arr[:, ~has, :], axis=0)
    return P.cross_section_rank(pd.DataFrame(comb, index=idx, columns=cols))


def sharpe(r):
    return (r.mean() * TD - RF) / (r.std(ddof=1) * np.sqrt(TD))


def maxdd(r):
    c = np.cumprod(1 + r)
    return (c / np.maximum.accumulate(c) - 1).min()


def scenario(base, alpha):
    port = P.build_portfolio(alpha, base["returns"])
    ic = information_coefficient(alpha, base["fwd"])
    return {"port": port, "ic": ic.reindex(base["returns"].index)}


def blocks(n, b, block, rng):
    nb = -(-n // block)
    st = rng.integers(0, n, (b, nb))
    return ((st[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(b, -1)[:, :n]


def boot(scs, b, block, seed):
    names = list(scs)
    n = len(scs[names[0]]["port"])
    idx = blocks(n, b, block, np.random.default_rng(seed))
    out = {}
    for k in names:
        r = scs[k]["port"].to_numpy()
        ic = scs[k]["ic"].to_numpy()
        rb = r[idx]
        sh = (rb.mean(axis=1) * TD - RF) / (rb.std(axis=1, ddof=1) * np.sqrt(TD))
        c = np.cumprod(1 + rb, axis=1)
        dd = (c / np.maximum.accumulate(c, axis=1) - 1).min(axis=1)
        out[k] = {"sharpe": sh, "maxdd": dd, "ic": np.nanmean(ic[idx], axis=1)}
    return out


def point(sc):
    r = sc["port"].to_numpy()
    return {"sharpe": float(sharpe(r)), "maxdd": float(maxdd(r)), "ic": float(np.nanmean(sc["ic"].to_numpy())),
            "ann_ret": float(r.mean() * TD)}


def q(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def table(scs, steps):
    bt = boot(scs, args.boot, args.block, args.seed)
    res = {k: {**point(v), **{f"{m}_ci": q(bt[k][m]) for m in ("sharpe", "maxdd", "ic")}} for k, v in scs.items()}
    deltas = {}
    for a, b in steps:
        d = {}
        for m in ("sharpe", "maxdd", "ic"):
            d[m] = float(res[b][m] - res[a][m])
            d[m + "_ci"] = q(bt[b][m] - bt[a][m])
        deltas[f"{a}->{b}"] = d
    return res, deltas


print("pipeline U0 (published universe)", flush=True)
b0 = pipeline(close0, vol0, None, sect)
print("U0 done", time.time() - t0, flush=True)

sc = {}
sc["A0_full_sample_ic"] = scenario(b0, combine_ic(b0["signals"], b0["ic"], "full"))
sc["A1_repo_shift1"] = scenario(b0, combine_ic(b0["signals"], b0["ic"], "trailing", lag=1))
sc["A2_purge5"] = scenario(b0, combine_ic(b0["signals"], b0["ic"], "trailing", lag=5))
sc["A_ew_control"] = scenario(b0, P.combine_signals(b0["signals"], method="equal_weight"))
for L in (2, 3, 4, 6, 8, 21):
    sc[f"A_lag{L}"] = scenario(b0, combine_ic(b0["signals"], b0["ic"], "trailing", lag=L))

repo_check = P.combine_signals(b0["signals"], ic_dict=b0["ic"], method="ic_weighted")
repro = {"combine_ic_equals_repo": bool(np.allclose(np.nan_to_num(repo_check.to_numpy(), nan=-1),
                                                       np.nan_to_num(combine_ic(b0["signals"], b0["ic"], "trailing", 1).to_numpy(), nan=-1))),
         "repo_port_sharpe": float(sharpe(P.build_portfolio(repo_check, b0["returns"]).to_numpy())),
         "repo_port_maxdd": float(maxdd(P.build_portfolio(repo_check, b0["returns"]).to_numpy())),
         "readme_ic_weighted": {"sharpe": -0.23, "maxdd": -0.433}, "readme_ew": {"sharpe": -1.96, "maxdd": -0.970}}
print(repro, flush=True)

# survivorship layers
allpx = pd.concat([close0, closeX], axis=1)
allvol = pd.concat([vol0, volX], axis=1)
memU = mem.reindex(columns=allpx.columns, fill_value=False)
avail = allpx.notna()
member_days = memU.sum().sum()
cov = {"member_days_total": int(mem.sum().sum()), "member_days_with_price": int((memU & avail).sum().sum()),
       "coverage": float((memU & avail).sum().sum() / mem.sum().sum()),
       "coverage_by_year": {str(y): float((memU & avail)[dates.year == y].sum().sum() / mem[dates.year == y].sum().sum()) for y in range(2015, 2025)},
       "published_member_days_not_pit": int((avail[close0.columns] & ~memU[close0.columns]).sum().sum()),
       "published_total_member_days": int(avail[close0.columns].sum().sum())}
mask_c = memU[close0.columns]
print("pipeline U1 cached-only gated", flush=True)
b1 = pipeline(close0, vol0, mask_c, sect)
sc["A3_pit_gate_published_names"] = scenario(b1, combine_ic(b1["signals"], b1["ic"], "trailing", lag=5))
print("pipeline U1 full PIT", flush=True)
b2 = pipeline(allpx, allvol, memU, sect)
sc["A4_pit_gate_plus_recovered"] = scenario(b2, combine_ic(b2["signals"], b2["ic"], "trailing", lag=5))
sc["A4_repo_lag_on_pit"] = scenario(b2, combine_ic(b2["signals"], b2["ic"], "trailing", lag=1))
sc["A4_ew_control"] = scenario(b2, P.combine_signals(b2["signals"], method="equal_weight"))

steps = [("A0_full_sample_ic", "A1_repo_shift1"), ("A1_repo_shift1", "A2_purge5"), ("A2_purge5", "A3_pit_gate_published_names"),
         ("A3_pit_gate_published_names", "A4_pit_gate_plus_recovered"), ("A1_repo_shift1", "A4_repo_lag_on_pit"),
         ("A0_full_sample_ic", "A4_pit_gate_plus_recovered")]
res, deltas = table(sc, steps)

f_miss = 1 - (memU & avail).sum(axis=1) / mem.sum(axis=1)
r4 = sc["A4_pit_gate_plus_recovered"]["port"].to_numpy()
sens = {}
for g in (-0.5, -0.25, -0.10, 0.0, 0.10, 0.25, 0.5):
    rr = r4 - f_miss.reindex(dates).fillna(0).to_numpy() * g / TD
    sens[str(g)] = {"sharpe": float(sharpe(rr)), "maxdd": float(maxdd(rr))}
cov["mean_missing_fraction"] = float(f_miss.mean())

# fundamentals layer: annual ROA = NetIncomeLoss / Assets, price-free
print("fundamentals", flush=True)
sec_manifest = json.load(open("data/sec/manifest.json"))


def annual(ticker, tag):
    try:
        d = json.load(open(f"data/sec/{ticker}__{tag}.json"))
    except FileNotFoundError:
        return None
    rows = []
    for unit in d["units"].values():
        for x in unit:
            if x.get("fp") != "FY" or not str(x.get("form", "")).startswith("10-K"):
                continue
            if "start" in x:
                dur = (pd.Timestamp(x["end"]) - pd.Timestamp(x["start"])).days
                if not 340 <= dur <= 390:
                    continue
            rows.append((x["end"], x["filed"], x["val"]))
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["end", "filed", "val"]).sort_values(["end", "filed"]).drop_duplicates("end", keep="first")
    df["end"], df["filed"] = pd.to_datetime(df["end"]), pd.to_datetime(df["filed"])
    return df


def roa_panel(close, dating):
    out = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    lags = []
    for t in close.columns:
        ni, sh = annual(t, "NetIncomeLoss"), annual(t, "Assets")
        if ni is None or sh is None:
            continue
        m = ni.merge(sh, on="end", suffixes=("_ni", "_sh"))
        if m.empty:
            continue
        m["avail"] = m["end"] if dating == "period_end" else m["filed_ni"].combine(m["filed_sh"], max)
        lags += list((m["filed_ni"].combine(m["filed_sh"], max) - m["end"]).dt.days)
        m = m.sort_values("avail").drop_duplicates("avail", keep="last")
        pos = np.searchsorted(close.index.values, m["avail"].values.astype("datetime64[ns]"), side="right")
        ser = pd.Series(np.nan, index=close.index)
        ser2 = pd.Series(np.nan, index=close.index)
        for p_, ni_v, sh_v in zip(pos, m["val_ni"], m["val_sh"]):
            if p_ < len(ser):
                ser.iloc[p_] = ni_v
                ser2.iloc[p_] = sh_v
        ni_f, sh_f = ser.ffill(limit=550), ser2.ffill(limit=550)
        out[t] = ni_f / sh_f
    return out, (float(np.median(lags)) if lags else None)


fund = {}
roa_pe, lag_med = roa_panel(close0, "period_end")
roa_fi, _ = roa_panel(close0, "filed")
cov_fund = {"median_filed_minus_period_end_days": lag_med, "names_with_factor": int(roa_fi.notna().any().sum()),
            "share_of_name_days": float(roa_fi.notna().mean().mean())}
MASK["m"] = None
sm0 = {t: s for t, s in sect.items() if t in close0.columns}
roa_sig = {}
for k, v in {"pe": roa_pe, "fi": roa_fi}.items():
    roa_sig[k] = R.sector_neutralize(_win(v), sm0)
for k in ("pe", "fi"):
    ic = information_coefficient(roa_sig[k], b0["fwd"])
    fund[f"B_roa_standalone_{k}"] = {"port": P.build_portfolio(roa_sig[k], b0["returns"]), "ic": ic.reindex(dates)}
    sg = dict(b0["signals"])
    sg["ROA"] = roa_sig[k]
    ic6 = dict(b0["ic"])
    ic6["ROA"] = ic
    fund[f"B_six_signal_purge5_{k}"] = scenario(b0, combine_ic(sg, ic6, "trailing", lag=5))
resB, deltasB = table(fund, [("B_roa_standalone_pe", "B_roa_standalone_fi"), ("B_six_signal_purge5_pe", "B_six_signal_purge5_fi")])

metrics = {"scenarios": res, "deltas": deltas, "reproduction": repro, "coverage": cov, "sensitivity_missing_names": sens,
           "fundamentals": {"scenarios": resB, "deltas": deltasB, "coverage": cov_fund},
           "block": args.block, "boot": args.boot}
data_files = [f"{args.cache}/sp500_close.parquet", f"{args.cache}/sp500_volume.parquet", "data/extra_close.parquet",
              "data/extra_volume.parquet", "data/raw/sp500_changes.csv", "data/raw/sp500_current_asof.csv", "data/sectors.json",
              "data/sec/manifest.json"]
write_result(args.out, metrics, seeds=[args.seed], data_files=data_files, config={"block": args.block, "boot": args.boot}, started=t0)
for k, v in res.items():
    print(f"{k:34s} sharpe {v['sharpe']:+.3f} {np.round(v['sharpe_ci'],2)} dd {v['maxdd']:+.3f} ic {v['ic']:+.4f}")
for k, v in deltas.items():
    print(f"{k:60s} dSharpe {v['sharpe']:+.3f} {np.round(v['sharpe_ci'],2)} dDD {v['maxdd']:+.3f} dIC {v['ic']:+.4f}")
print(cov)
print(sens)
for k, v in resB.items():
    print(k, round(v["sharpe"], 3), round(v["ic"], 4))
print(deltasB, cov_fund)
