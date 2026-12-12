import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from causalframe.stats import wilson

H = json.load(open("results/heldout_run1.json"))["metrics"]["cases"]
E = {r["id"]: r for r in json.load(open("results/external_heldout.json"))["metrics"]["rows"]}
TA = {r["id"]: r for r in json.load(open("results/taint2_heldout.json"))["metrics"]["cases"]}
dets = {
    "Static AST (mine)": ("#D55E00", lambda r: r["static_ast"]),
    "quant-backtest-guard": ("#E69F00", lambda r: E[r["id"]]["tools"]["quant_backtest_guard"]["status"] == "leak"),
    "Canary (mine)": ("#0072B2", lambda r: r["canary"]),
    "peekahead": ("#56B4E9", lambda r: E[r["id"]]["tools"]["peekahead"]["status"] == "leak"),
    "futureleak": ("#009E73", lambda r: E[r["id"]]["tools"]["futureleak"]["status"] == "leak"),
}
mut = [r for r in H if r["kind"] == "mutant"]
ctl = [r for r in H if r["kind"] == "control"]
rows = [(f"Class {k}" + (" (hard)" if k == "H" else ""), [r for r in mut if r["cls"] == k]) for k in "ABCDEFGH"]
rows += [("All 47 mutants", mut), ("Non-H mutants (37)", [r for r in mut if r["cls"] != "H"]), ("False positives, 15 controls", ctl)]
fig, ax = plt.subplots(figsize=(9.5, 7))
for i, (lab, sub) in enumerate(rows):
    for j, (nm, (col, f)) in enumerate(dets.items()):
        k = sum(bool(f(r)) for r in sub)
        p = k / len(sub)
        lo, hi = wilson(k, len(sub))
        y = i + (j - 2) * 0.15
        ax.plot([lo, hi], [y, y], color=col, lw=2)
        ax.plot([p], [y], "o", color=col, ms=4.5, label=nm if i == 0 else None)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows])
ax.invert_yaxis()
ax.axhline(len(rows) - 1.5, color="#ccc", lw=0.8)
ax.set_xlim(0, 1.02)
ax.set_xlabel("Rate with Wilson 95% interval, independently authored held-out set")
ax.set_title("Held-out corpus written by a separate agent: perturbation tools tie, class H is hard for all", loc="left", fontsize=10.5)
ax.legend(loc="lower left", fontsize=8, frameon=False, bbox_to_anchor=(0.0, 0.1))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
tn = sum(r["status"] == "leak" for r in TA.values() if r["kind"] == "mutant")
fig.text(0.01, 0.005, f"Runtime taint (not shown): flags {tn}/47, 43 hit unsupported operations. Corpus author saw no detector code. Panel seed 2000.", fontsize=7, color="#555")
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig("charts/heldout_comparison.png", dpi=160)
print("ok")
