import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmarks.registry import load_all, panel
from causalframe.canary import _as_array, _changed_rows, perturb
from causalframe.manifest import write_result

warnings.simplefilter("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=500)
ap.add_argument("--out", default="results/oracle.json")
ap.add_argument("--workers", type=int, default=16)
args = ap.parse_args()


def run(cid):
    c = next(x for x in load_all() if x.id == cid)
    px = panel(args.seed)
    n = len(px)
    base = _as_array(c.fn(px), n)
    hits = 0
    first = None
    for probe in ("shock", "nan", "permute"):
        for cut in range(30, n - 1):
            try:
                out = _as_array(c.fn(perturb(px, cut + 1, probe, np.random.default_rng(cut))), n)
            except Exception:
                continue
            if _changed_rows(base[: cut + 1], out[: cut + 1], 1e-9, 1e-12).any():
                hits += 1
                if first is None:
                    first = (probe, cut)
                if c.kind == "mutant":
                    return cid, hits, first
    return cid, hits, first


if __name__ == "__main__":
    t0 = time.time()
    ids = [c.id for c in load_all()]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(run, ids))
    kinds = {c.id: c.kind for c in load_all()}
    bad = [r[0] for r in res if (kinds[r[0]] == "mutant") != (r[1] > 0)]
    for r in res:
        print(r[0], kinds[r[0]], r[1], r[2], flush=True)
    print("MISLABELED:", bad)
    write_result(
        args.out,
        {"mislabeled": bad, "n_cases": len(res), "hits": {r[0]: r[1] for r in res}},
        seeds=[args.seed],
        started=t0,
    )
