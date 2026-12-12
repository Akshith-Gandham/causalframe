import csv
import json

rows = []


def val(path, spec):
    cur = json.load(open(path))["metrics"]
    for k in spec.split("."):
        cur = cur[k]
    return cur


def add(cid, text, path, spec, tol, cav="", ci=None):
    v = val(path, spec)
    lo, hi = ci if ci else ("", "")
    rows.append({"claim_id": cid, "claim_text": text, "result_file": path, "json_path": spec, "expected_value": repr(float(v)),
                 "tol": tol, "git_sha": "", "ci_low": lo, "ci_high": hi, "stochastic": "1" if ci else "0", "caveats": cav})


T = "results/test_run1.json"
CAV = "Test split, 50 author-written mutants, 15 author-written controls, single panel seed 1000, single K=8 cut draw"
for d, nm in [("hybrid", "Pre-registered hybrid (static or canary or splitter)"), ("canary", "Canary"), ("static_ast", "Static AST"),
              ("canary_splitter", "Canary plus splitter (post hoc)"), ("truncation", "Truncation ablation")]:
    m = val(T, d)
    add(f"b.{d}.hits", f"{nm}: mutants detected of 50", T, f"{d}.hits", 1e-9, CAV)
    add(f"b.{d}.recall", f"{nm}: recall", T, f"{d}.recall", 1e-9, CAV, (m["recall_lo"], m["recall_hi"]))
    add(f"b.{d}.fp", f"{nm}: controls flagged of 15", T, f"{d}.fp", 1e-9, CAV)
for k in "ABCDEFG":
    add(f"b.canary.class{k}", f"Canary hits in class {k}", T, f"canary.by_class.{k}.hits", 1e-9, CAV)
    add(f"b.static.class{k}", f"Static AST hits in class {k}", T, f"static_ast.by_class.{k}.hits", 1e-9, CAV)
add("b.canary.median_s", "Canary median audit seconds (16-worker pool)", T, "canary_latency.median_s", 0.05, "toy 500x8 panel")
R = "results/robustness.json"
RC = "Same test cases and panel, 30 audit seeds (random cuts); robustness analysis, not the headline run"
add("r.canary.mean_recall", "Canary mean recall over 30 audit seeds", R, "canary.mean_recall", 1e-6, RC)
add("r.canary.min_recall", "Canary worst-seed recall", R, "canary.min_recall", 1e-6, RC)
add("r.canary.max_recall", "Canary best-seed recall", R, "canary.max_recall", 1e-6, RC)
add("r.canary.classF", "Canary mean per-case hit rate, class F", R, "canary.by_class_mean_rate.F", 1e-6, RC)
add("r.canary.fp", "Canary max false positives over seeds", R, "canary.max_fp", 1e-9, RC)
add("r.trunc.fp", "Truncation mean false positives over seeds", R, "truncation.mean_fp", 1e-6, RC)
add("r.static.strict", "Static hits excluding label-shift-only hits in D and F", R, "static_two_ways.excluding_label_shift_only_DF", 1e-9, RC)
add("r.latency.median", "Canary median seconds, single process", R, "single_process_latency.median_s", 0.03, "toy 500x8 panel")
A = "results/autopsy.json"
AC = "IC-weighted alpha portfolio, 2015-2024, circular block bootstrap block=21 B=2000; survivorship rows are a partial reconstruction"
S = val(A, "scenarios")
for k, nm in [("A0_full_sample_ic", "full-sample IC weights"), ("A1_repo_shift1", "repo IC.shift(1)"), ("A2_purge5", "5-day purge"),
              ("A3_pit_gate_published_names", "PIT gate on published names"), ("A4_pit_gate_plus_recovered", "PIT gate plus recovered names"),
              ("A_ew_control", "equal-weight control")]:
    add(f"a.{k}.sharpe", f"Sharpe, {nm}", A, f"scenarios.{k}.sharpe", 1e-6, AC, S[k]["sharpe_ci"])
    add(f"a.{k}.maxdd", f"Max drawdown, {nm}", A, f"scenarios.{k}.maxdd", 1e-6, AC, S[k]["maxdd_ci"])
    add(f"a.{k}.ic", f"Mean IC of combined alpha, {nm}", A, f"scenarios.{k}.ic", 1e-7, AC, S[k]["ic_ci"])
for L in (2, 3, 4, 6, 8, 21):
    add(f"a.lag{L}.sharpe", f"Sharpe with IC lag {L}", A, f"scenarios.A_lag{L}.sharpe", 1e-6, AC, S[f"A_lag{L}"]["sharpe_ci"])
for d, nm in [("A0_full_sample_ic->A1_repo_shift1", "full-sample to shift(1)"), ("A1_repo_shift1->A2_purge5", "shift(1) to 5-day purge"),
              ("A2_purge5->A3_pit_gate_published_names", "purge to PIT gate published names"),
              ("A3_pit_gate_published_names->A4_pit_gate_plus_recovered", "adding recovered names"),
              ("A0_full_sample_ic->A4_pit_gate_plus_recovered", "all layers")]:
    D = val(A, "deltas")[d]
    add(f"a.d.{d}.sharpe", f"Change in Sharpe, {nm}", A, f"deltas.{d}.sharpe", 1e-6, AC, D["sharpe_ci"])
    add(f"a.d.{d}.maxdd", f"Change in max drawdown, {nm}", A, f"deltas.{d}.maxdd", 1e-6, AC, D["maxdd_ci"])
add("a.repro.sharpe", "Repo IC-weighted Sharpe as reproduced (README: -0.23)", A, "reproduction.repo_port_sharpe", 1e-6)
add("a.repro.maxdd", "Repo IC-weighted max drawdown as reproduced (README: -0.433)", A, "reproduction.repo_port_maxdd", 1e-6)
add("a.cov.total", "Share of PIT member-days with a price", A, "coverage.coverage", 1e-6, "Wikipedia change log revision 1267185833 rewound from the 2025-01 list")
add("a.cov.2015", "Share of PIT member-days with a price, 2015", A, "coverage.coverage_by_year.2015", 1e-6)
add("a.cov.2024", "Share of PIT member-days with a price, 2024", A, "coverage.coverage_by_year.2024", 1e-6)
add("a.fund.lag", "Median days from fiscal period end to 10-K filing", A, "fundamentals.coverage.median_filed_minus_period_end_days", 1e-9)
FD = val(A, "fundamentals.deltas")
for d, nm in [("B_roa_standalone_pe->B_roa_standalone_fi", "standalone ROA factor"), ("B_six_signal_purge5_pe->B_six_signal_purge5_fi", "six-signal portfolio")]:
    add(f"a.fund.{d}.sharpe", f"Change in Sharpe, period-end dating to filing dating, {nm}", A, f"fundamentals.deltas.{d}.sharpe", 1e-6, "Added factor is annual ROA, not part of the audited strategy", FD[d]["sharpe_ci"])
HO = "results/heldout_run1.json"
HC = "Independently authored held-out set (47 mutants incl. 10 hard class H, 15 controls), panel seed 2000, frozen at commit a718a4b, run once"
for d, nm in [("static_ast", "Static AST"), ("canary", "Canary"), ("hybrid", "Pre-registered hybrid"), ("truncation", "Truncation"), ("canary_splitter", "Canary plus splitter")]:
    m = val(HO, d)
    add(f"h.{d}.hits", f"Held-out: {nm} mutants detected of 47", HO, f"{d}.hits", 1e-9, HC)
    add(f"h.{d}.recall", f"Held-out: {nm} recall", HO, f"{d}.recall", 1e-9, HC, (m["recall_lo"], m["recall_hi"]))
    add(f"h.{d}.fp", f"Held-out: {nm} controls flagged of 15", HO, f"{d}.fp", 1e-9, HC)
add("h.canary.classH", "Held-out: canary hits in hard class H of 10", HO, "canary.by_class.H.hits", 1e-9, HC)
RH = "results/robustness_heldout.json"
add("h.r.canary.mean", "Held-out: canary mean recall over 30 audit seeds", RH, "canary.mean_recall", 1e-6, HC)
add("h.r.canary.fp", "Held-out: canary max false positives over 30 audit seeds", RH, "canary.max_fp", 1e-9, HC)
for sp, f, c in (("test", "results/external_test.json", "Test split, author-written"), ("heldout", "results/external_heldout.json", HC)):
    ext = val(f, "tools")
    for tool in ("peekahead", "futureleak", "quant_backtest_guard", "qtype"):
        r = ext[tool]["recall"]
        add(f"x.{sp}.{tool}.hits", f"{sp}: {tool} mutants detected", f, f"tools.{tool}.recall.hits", 1e-9, c + "; adapter in scripts/12_external.py")
        add(f"x.{sp}.{tool}.recall", f"{sp}: {tool} recall", f, f"tools.{tool}.recall.value", 1e-6, c, tuple(r["wilson95"]))
        add(f"x.{sp}.{tool}.fp", f"{sp}: {tool} controls flagged", f, f"tools.{tool}.false_positives.flagged", 1e-9, c)
for sp, tag in (("test", "test"), ("heldout", "held-out")):
    for ver, fn in (("v1", f"results/taint_{sp}.json"), ("v2", f"results/taint2_{sp}.json")):
        add(f"t.{ver}.{sp}.hits", f"Runtime taint {ver}, {tag}: mutants flagged", fn, "hits", 1e-9, "Gaps are unsupported operations, not clean")
        add(f"t.{ver}.{sp}.gap", f"Runtime taint {ver}, {tag}: mutants hitting an unsupported operation", fn, "gap_mut", 1e-9)
        add(f"t.{ver}.{sp}.silent", f"Runtime taint {ver}, {tag}: mutants reported clean (silent misses)", fn, "silent_miss_mut", 1e-9)
        add(f"t.{ver}.{sp}.fp", f"Runtime taint {ver}, {tag}: controls flagged", fn, "fp", 1e-9)
add("t.overhead.small", "Taint overhead, median over ops, 500x8", "results/taint2_test.json", "overhead.500x8.median", 0.5, "ratio to plain pandas, best of repeats")
add("t.overhead.large", "Taint overhead, median over ops, 5000x50", "results/taint2_test.json", "overhead.5000x50.median", 0.5)
add("t.overhead.ffill", "Taint overhead, ffill, 500x8 (worst op)", "results/taint2_test.json", "overhead.500x8.ffill", 8.0)
W = "results/realworld_ta.json"
WC = "Real code, ta (bukosabino/ta) at commit a890410, function API, SPY and AAPL first 800 trading days, 10 audit seeds, flag on either frame"
add("w.ta.funcs", "ta: public indicator functions audited", W, "n_funcs", 1e-9, WC)
add("w.ta.variants", "ta: function/option variants audited", W, "n_variants", 1e-9, WC)
add("w.ta.flagged", "ta: variants flagged by the canary", W, "n_flagged", 1e-9, WC)
add("w.ta.errored", "ta: variants that errored on every frame", W, "n_errored", 1e-9, WC)
Q = "results/realworld_qt.json"
QC = "Real code, je-suis-tm/quant-trading signal functions run on pandas 1.5.3, SPY and AAPL first 600 trading days, 10 audit seeds"
add("w.qt.cases", "quant-trading: signal functions audited", Q, "n", 1e-9, QC)
TT = "results/triage_ta.json"
TQ = "results/triage_qt.json"
SR = "results/shooting_star_repro.json"
add("w.star.spy.removed", "Shooting Star (relaxed params): SPY entries removed by changing only the next day's High", SR, "cases.SPY.relaxed.removed_by_changing_only_next_day_high", 1e-9, "Default params produce 0 entries on SPY and AAPL")
add("w.star.spy.entries", "Shooting Star (relaxed params): SPY entries tested", SR, "cases.SPY.relaxed.tested", 1e-9)
add("w.star.aapl.removed", "Shooting Star (relaxed params): AAPL entries removed by changing only the next day's High", SR, "cases.AAPL.relaxed.removed_by_changing_only_next_day_high", 1e-9)
add("w.star.aapl.entries", "Shooting Star (relaxed params): AAPL entries tested", SR, "cases.AAPL.relaxed.tested", 1e-9)
with open("CLAIMS.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), "claims")
