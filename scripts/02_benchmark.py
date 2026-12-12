import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from statistics import median

import numpy as np

from benchmarks.registry import load_all, panel
from causalframe.canary import audit, audit_truncation
from causalframe.manifest import write_result
from causalframe.sklearn_audit import check_splitter
from causalframe.static_ast import scan
from causalframe.stats import wilson

warnings.simplefilter("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True, choices=["dev", "test", "heldout"])
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--probes", default="nan,shock,permute,gap")
ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=16)
args = ap.parse_args()


def run(cid):
    c = next(x for x in load_all() if x.id == cid)
    px = panel(args.seed)
    t = time.perf_counter()
    findings = scan(c.path, c.func, root=".")
    t_ast = time.perf_counter() - t
    rep = audit(c.fn, px, probes=tuple(args.probes.split(",")), k=args.k, seed=args.seed)
    trunc = audit_truncation(c.fn, px, k=args.k, seed=args.seed)
    cv_problems = check_splitter(c.cv[0](), len(px), c.cv[1]) if c.cv else []
    return {
        "id": c.id,
        "cls": c.cls,
        "kind": c.kind,
        "static_ast": bool(findings),
        "static_rules": sorted({f.rule for f in findings}),
        "canary": rep.leaked,
        "canary_probe": rep.leaks[0].probe if rep.leaks else None,
        "canary_lead": rep.leaks[0].lead if rep.leaks else None,
        "canary_errors": len(rep.errors),
        "canary_nondeterministic": rep.nondeterministic,
        "canary_calls": rep.calls,
        "canary_seconds": rep.seconds,
        "truncation": trunc.leaked,
        "splitter": bool(cv_problems),
        "hybrid": bool(findings) or rep.leaked or bool(cv_problems),
        "canary_splitter": rep.leaked or bool(cv_problems),
        "static_seconds": t_ast,
    }


def summarize(rows):
    out = {}
    muts = [r for r in rows if r["kind"] == "mutant"]
    ctls = [r for r in rows if r["kind"] == "control"]
    for det in ["static_ast", "canary", "truncation", "splitter", "hybrid", "canary_splitter"]:
        k = sum(r[det] for r in muts)
        lo, hi = wilson(k, len(muts))
        fp = sum(r[det] for r in ctls)
        flo, fhi = wilson(fp, len(ctls))
        d = {"hits": k, "n_mut": len(muts), "recall": k / len(muts), "recall_lo": lo, "recall_hi": hi,
             "fp": fp, "n_ctl": len(ctls), "fpr": fp / len(ctls), "fpr_lo": flo, "fpr_hi": fhi, "by_class": {}}
        for cl in sorted({r["cls"] for r in muts}):
            sub = [r for r in muts if r["cls"] == cl]
            kk = sum(r[det] for r in sub)
            a, b = wilson(kk, len(sub))
            d["by_class"][cl] = {"hits": kk, "n": len(sub), "recall": kk / len(sub), "lo": a, "hi": b}
        out[det] = d
    secs = [r["canary_seconds"] for r in rows]
    out["canary_latency"] = {"median_s": median(secs), "p95_s": float(np.quantile(secs, 0.95)),
                             "median_calls": median(r["canary_calls"] for r in rows)}
    out["static_latency"] = {"median_s": median(r["static_seconds"] for r in rows)}
    return out


if __name__ == "__main__":
    t0 = time.time()
    ids = [c.id for c in load_all() if c.split == args.split]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(run, ids))
    metrics = summarize(rows)
    metrics["cases"] = rows
    for det in ["static_ast", "canary", "truncation", "splitter", "hybrid", "canary_splitter"]:
        m = metrics[det]
        print(f"{det:11s} recall {m['hits']}/{m['n_mut']} = {m['recall']:.3f} [{m['recall_lo']:.3f},{m['recall_hi']:.3f}]  FP {m['fp']}/{m['n_ctl']}")
        print("   ", {k: f"{v['hits']}/{v['n']}" for k, v in m["by_class"].items()})
    print(metrics["canary_latency"], metrics["static_latency"])
    write_result(args.out, metrics, seeds=[args.seed],
                 config={"split": args.split, "k": args.k, "probes": args.probes}, started=t0)
