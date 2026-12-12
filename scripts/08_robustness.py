import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmarks.registry import load_all, panel
from causalframe.canary import audit, audit_truncation
from causalframe.manifest import write_result
from causalframe.stats import wilson

warnings.simplefilter("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1000)
ap.add_argument("--split", default="test")
ap.add_argument("--audit-seeds", type=int, default=30)
ap.add_argument("--first-run", default="results/test_run1.json")
ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=16)
args = ap.parse_args()


def run(job):
    cid, s = job
    c = next(x for x in load_all() if x.id == cid)
    px = panel(args.seed)
    return cid, s, audit(c.fn, px, seed=s).leaked, audit_truncation(c.fn, px, seed=s).leaked


if __name__ == "__main__":
    t0 = time.time()
    cases = [c for c in load_all() if c.split == args.split]
    kind = {c.id: c.kind for c in cases}
    cls = {c.id: c.cls for c in cases}
    jobs = [(c.id, s) for c in cases for s in range(args.audit_seeds)]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(run, jobs, chunksize=4))
    out = {"canary": {}, "truncation": {}}
    for det, j in (("canary", 2), ("truncation", 3)):
        rate = {c.id: float(np.mean([r[j] for r in res if r[0] == c.id])) for c in cases}
        muts = [i for i in rate if kind[i] == "mutant"]
        ctls = [i for i in rate if kind[i] == "control"]
        per_seed = [sum(r[j] for r in res if r[1] == s and kind[r[0]] == "mutant") / len(muts) for s in range(args.audit_seeds)]
        fp_seed = [sum(r[j] for r in res if r[1] == s and kind[r[0]] == "control") for s in range(args.audit_seeds)]
        by_cls = {}
        for k in sorted({cls[i] for i in muts}):
            ids = [i for i in muts if cls[i] == k]
            by_cls[k] = float(np.mean([rate[i] for i in ids]))
        out[det] = {"mean_recall": float(np.mean(per_seed)), "min_recall": float(min(per_seed)), "max_recall": float(max(per_seed)),
                    "sd_recall": float(np.std(per_seed, ddof=1)), "mean_fp": float(np.mean(fp_seed)), "max_fp": int(max(fp_seed)),
                    "seeds_meeting_recall_92": int(sum(p >= 0.92 for p in per_seed)), "n_seeds": args.audit_seeds,
                    "by_class_mean_rate": by_cls, "case_rate": rate}

    first = json.load(open(args.first_run))["metrics"]["cases"]
    mut = [r for r in first if r["kind"] == "mutant"]
    ctl = [r for r in first if r["kind"] == "control"]
    label_only = lambda r: r["static_rules"] == ["NEG_SHIFT"] and r["cls"] in ("D", "F")
    strict = sum(r["static_ast"] and not label_only(r) for r in mut)
    strict_fp = sum(r["static_ast"] and not label_only(r) for r in ctl)
    out["static_two_ways"] = {"all_hits": sum(r["static_ast"] for r in mut), "excluding_label_shift_only_DF": strict,
                              "n_mut": len(mut), "wilson_strict": list(wilson(strict, len(mut))),
                              "fp_all": sum(r["static_ast"] for r in ctl), "fp_strict": strict_fp,
                              "label_shift_only_hits": sum(label_only(r) for r in mut)}

    lat = []
    for c in cases:
        px = panel(args.seed)
        t = time.perf_counter()
        audit(c.fn, px, seed=args.seed)
        lat.append(time.perf_counter() - t)
    out["single_process_latency"] = {"median_s": float(np.median(lat)), "p95_s": float(np.quantile(lat, 0.95)), "max_s": float(max(lat))}
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "case_rate"} if isinstance(v, dict) and "case_rate" in v else v for k, v in out.items()}, indent=1))
    write_result(args.out, out, seeds=list(range(args.audit_seeds)), config={"panel_seed": args.seed, "split": args.split}, started=t0)
