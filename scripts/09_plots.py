import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

T = json.load(open("results/test_run1.json"))["metrics"]
R = json.load(open("results/robustness.json"))["metrics"]
A = json.load(open("results/autopsy.json"))["metrics"]
C = {"static_ast": "#D55E00", "canary": "#0072B2", "hybrid": "#009E73", "canary_splitter": "#CC79A7"}
N = {"static_ast": "Static AST", "canary": "Canary", "hybrid": "Hybrid (pre-registered)", "canary_splitter": "Canary + splitter (post hoc)"}

fig, ax = plt.subplots(figsize=(9, 6.2))
rows = [(f"Class {k}", k) for k in "ABCDEFG"] + [("All 50 mutants", None), ("False positives, 15 controls", "fp")]
for i, (lab, k) in enumerate(rows):
    for j, d in enumerate(C):
        m = T[d]
        if k is None:
            p, lo, hi = m["recall"], m["recall_lo"], m["recall_hi"]
        elif k == "fp":
            p, lo, hi = m["fpr"], m["fpr_lo"], m["fpr_hi"]
        else:
            b = m["by_class"][k]
            p, lo, hi = b["recall"], b["lo"], b["hi"]
        y = i + (j - 1.5) * 0.17
        ax.plot([lo, hi], [y, y], color=C[d], lw=2, solid_capstyle="round")
        ax.plot([p], [y], "o", color=C[d], ms=5, label=N[d] if i == 0 else None)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows])
ax.invert_yaxis()
ax.axvline(0.92, color="#999", lw=0.8, ls=":")
ax.axhline(len(rows) - 1.5, color="#ccc", lw=0.8)
ax.set_xlim(0, 1.02)
ax.set_xlabel("Rate with Wilson 95% interval (test split, n=7 to 8 per class, 50 mutants, 15 controls)")
ax.set_title("Leak detectors on a self-written benchmark: recall by class, false positives below", loc="left", fontsize=11)
ax.legend(loc="lower left", fontsize=8, frameon=False, bbox_to_anchor=(0.0, 0.12))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.text(0.01, 0.005, "Mutants and controls written by the detector's author. Dotted line: 92% recall target. Static class F hits are label shift(-h) in the helper, not the CV leak (excluding those, static recall is 18/50).", fontsize=7, color="#555")
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig("charts/detector_comparison.png", dpi=160)

S = A["scenarios"]
D = A["deltas"]
seq = [("A0_full_sample_ic", "Full-sample\nIC weights"), ("A1_repo_shift1", "Repo fix:\nIC.shift(1)"), ("A2_purge5", "Purge 5 days\n(label horizon)"),
       ("A3_pit_gate_published_names", "PIT membership,\npublished names"), ("A4_pit_gate_plus_recovered", "+ recovered\nremoved names")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.5, 1]})
x = np.arange(len(seq))
vals = [S[k]["sharpe"] for k, _ in seq]
lo = [S[k]["sharpe_ci"][0] for k, _ in seq]
hi = [S[k]["sharpe_ci"][1] for k, _ in seq]
a1.bar(x, vals, color=["#999", "#0072B2", "#D55E00", "#CC79A7", "#CC79A7"], width=0.6)
a1.errorbar(x, vals, yerr=[np.array(vals) - lo, np.array(hi) - vals], fmt="none", ecolor="k", capsize=3, lw=1)
for i, v in enumerate(vals):
    a1.text(i, lo[i] - 0.12, f"{v:+.2f}", ha="center", va="top", fontsize=9)
a1.axhline(0, color="k", lw=0.6)
a1.set_xticks(x)
a1.set_xticklabels([s for _, s in seq], fontsize=8)
a1.set_ylim(-2.9, 0.5)
a1.set_ylabel("Sharpe, IC-weighted alpha portfolio, 2015-2024")
a1.set_title("Each correction applied in turn (95% block-bootstrap CI)", loc="left", fontsize=10)
lags = [1, 2, 3, 4, 5, 6, 8, 21]
key = {1: "A1_repo_shift1", 5: "A2_purge5", **{L: f"A_lag{L}" for L in (2, 3, 4, 6, 8, 21)}}
a2.errorbar(lags, [S[key[L]]["sharpe"] for L in lags], yerr=[[S[key[L]]["sharpe"] - S[key[L]]["sharpe_ci"][0] for L in lags], [S[key[L]]["sharpe_ci"][1] - S[key[L]]["sharpe"] for L in lags]], fmt="o-", color="#0072B2", capsize=3)
a2.axhline(S["A_ew_control"]["sharpe"], color="#999", ls="--", lw=1)
a2.text(21, S["A_ew_control"]["sharpe"] + 0.05, "equal-weight", ha="right", fontsize=8, color="#555")
a2.axvline(5, color="#D55E00", lw=0.8, ls=":")
a2.set_xlabel("IC lag in days (5-day forward-return label)")
a2.set_title("Sharpe vs IC lag", loc="left", fontsize=10)
for a in (a1, a2):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.text(0.01, 0.005, "Survivorship bars: partial reconstruction, 88.7% of PIT member-days have prices; net survivorship sign not established.", fontsize=7, color="#555")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("charts/alpha_pit_waterfall.png", dpi=160)
print("ok")
