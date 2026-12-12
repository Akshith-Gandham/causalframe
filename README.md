# CausalFrame

![python](https://img.shields.io/badge/python-3.11%2B-blue) ![mypy](https://img.shields.io/badge/mypy-strict-blue) ![ruff](https://img.shields.io/badge/lint-ruff-informational) ![license](https://img.shields.io/badge/license-MIT-green)

**Question.** Can a perturbation test ("change the future, see whether the past moves") find look-ahead leaks that a static linter misses, how does it compare with the published tools that already do this, and what does it show when pointed at a real factor backtest?
**Result.** On an independently authored held-out set of 47 leaks and 15 clean controls, my canary catches 40 (85%) with 0 false positives; `peekahead` catches 41 and `futureleak` 39, so on this task the method is a tie with published tools, not an improvement. Every perturbation tool finds 37 of 37 leaks outside the hard class and only 2 to 4 of 10 in it. Static linters find 3 to 21 of 47. On the existing factor pipeline, the headline Sharpe of -0.24 falls to -1.61 once IC weights respect the 5-day label horizon.
**Limits.** The canary method is not new. My own 50-leak test set is author-written, and the pre-registered target there (hybrid recall at least 92% with at most 1 of 15 false positives) was missed on the false-positive half. The runtime taint layer flags only 3 of 47 held-out leaks because most code escapes to numpy. Survivorship in the autopsy is a partial reconstruction.

![detector comparison](charts/detector_comparison.png)

## What this is and is not

- Counterfactual canary (`src/causalframe/canary.py`): perturbs rows after a cut (NaN, shock, permutation, a blanked gap), compares output rows at or before the cut, and bisects for the farthest source row. Prior art: see [docs/PRIOR_ART.md](docs/PRIOR_ART.md). I did not read the code of those tools and did not run them; the static baseline here is my own reimplementation of the public linters' rule lists, not those tools.
- Static AST baseline (`static_ast.py`): negative shifts, backward fill, centered windows, full-sample statistics/scalers, forward `merge_asof`, shuffled splits, future indexing, following calls into helpers.
- CV splitter check (`sklearn_audit.py`): flags train/test label-window overlap. It is given the splitter and the label horizon as input.
- Runtime taint (`taint.py`): `CausalFrame` carries, per cell, the latest source row that contributed; unsupported operations raise a gap instead of dropping taint. Opt-in debug mode, see below.

## Benchmark (test split, run once)

50 mutants in 7 classes (A shifts, B fills and centered windows, C full-sample statistics, D target-derived features, E resample and merge alignment, F cross-validation, G universe and adjustment), 15 clean controls (causal Kalman filters, expanding statistics, purged CV, float32 reductions, lagged groupbys, label shifts that are lagged back). 20 dev mutants and 6 dev controls were used for design. Pre-registered in [HYPOTHESES.md](HYPOTHESES.md) with dated amendments.

| Detector | Recall | Wilson 95% | Controls flagged |
|---|---|---|---|
| Static AST | 30/50 | 46% to 72% | 2/15 |
| Canary | 47/50 | 84% to 98% | 0/15 |
| Hybrid (pre-registered: static or canary or splitter) | 50/50 | 93% to 100% | 2/15 |
| Canary + splitter (post hoc) | 50/50 | 93% to 100% | 0/15 |
| Truncation (ablation) | 49/50 | 89% to 100% | 1/15 |

- **H1a (primary) fails as pre-registered.** The hybrid reaches the recall bar but flags K08 and K19, both through the static rule on label construction (`shift(-h)` then lagged back). The `canary + splitter` variant passes both numbers but was defined after seeing dev results, and its splitter half is told the true CV object and horizon.
- **The canary's three misses (F05, F06, F10) are a property of random cuts.** Over 30 audit seeds on the same data the canary averages 95.1% recall (92% to 98%), 0 false positives in all seeds, but class F (label overlap near fold boundaries) is hit only 68% of the time. Perturbing the future rarely lands close enough to a fold boundary.
- **The static baseline is credited for wrong reasons in D and F.** 12 of its 30 hits are a bare `NEG_SHIFT` on a label built with `shift(-h)`; it also fires on 2 clean controls for the same reason. Counting only other hits it gets 18/50 (24% to 50%). Several test mutants in A, E and G are written to avoid named rules, so low static recall there is partly by construction. My pre-registered prediction (static at least 80% on classes A and B) was wrong: it scored 3/8 and 4/7.
- Truncation scores well here but flags length-dependent clean code (the purged-CV control K08 on test, an adaptive-window control on dev), which is why it was not the default.
- Cost: median 0.05 s per canary audit single process on a 500 x 8 panel, p95 0.77 s.
- Known blind spots, with no mutants in the benchmark to measure them: unseeded randomness (reported as `nondeterministic`, not clean or leaky), hidden state or caching, leaks that need rare conditions.

## Independent held-out set and published tools

A separate agent, shown no detector code, results or this repo's other corpora, wrote 47 mutants (classes A to G plus a hard class H: hidden state, caches, rare triggers, unseeded randomness, tiny leaks, label-dependence) and 15 controls. It was frozen in git (commit a718a4b) and each detector was scored on it once, on a panel seed chosen in advance. The published tools (`peekahead`, `futureleak`, `quant-backtest-guard`, `qtype`) were run as published through adapters in `scripts/12_external.py`; static tools were given the function plus the helpers it calls.

![held-out comparison](charts/heldout_comparison.png)

| Detector | Held-out recall | Wilson 95% | Controls flagged | My test split |
|---|---|---|---|---|
| peekahead | 41/47 | 75% to 94% | 0/15 | 50/50, 1/15 flagged |
| Canary (mine) | 40/47 | 72% to 93% | 0/15 | 47/50, 0/15 flagged |
| futureleak | 39/47 | 70% to 91% | 0/15 | 49/50, 1/15 flagged |
| Static AST (mine) | 21/47 | 31% to 59% | 6/15 | 30/50, 2/15 flagged |
| quant-backtest-guard | 7/47 | 7% to 28% | 2/15 | 13/50, 0/15 flagged |
| qtype | 3/47 | 2% to 17% | 1/15 | 6/50, 0/15 flagged |

- **Pre-registered predictions that held:** canary recall below 94% (85%); class H mostly missed (canary 3/10, peekahead 4/10, futureleak 2/10); static below 60% (45%).
- **One that did not:** I expected independent mutants to be harder for the canary than my own. They were not: on the 37 non-H held-out mutants all three perturbation tools score 37/37. Everything the held-out set adds is in class H.
- **Why class H is missed.** Value perturbation cannot see a cache keyed on column names (X38), a leak that fires only if a move exceeds 25% (X39), only on one calendar date (X40), only on column reordering (X46), or through the index labels alone (X45). Length-based truncation catches some of these (X41, X43, X45) at the price of flagging length-dependent clean code. My canary reports unseeded randomness (X43) as `nondeterministic`, which counts as a miss, not as clean.
- **peekahead's one-mutant edge** is within noise. It uses row removal plus perturbation. On my test split it also flagged the purged-CV control K08, which the canary did not.
- The static AST rows are inflated for D and F: label construction with `shift(-h)` triggers the rule on every case in those classes, and also on 6 of the 15 held-out controls.
- Audit-seed robustness on the held-out set: canary mean recall 82.9% over 30 random cut draws (79% to 85%), 0 false positives in every draw.

## Runtime taint (debug mode)

`CausalFrame` wraps a DataFrame and a parallel taint object. Elementwise ops take the max, rolling windows the window max, cumulative ops the running max, reductions over the time axis take the global max, `shift(-k)` and centered windows push taint to later rows. An output cell leaks if its taint is later than its own row label. Anything without a rule raises `TaintGap`; a gap is reported as unsupported, never as clean. Pre-registered kill criteria are in HYPOTHESES.md (amendment 4).

| Split | Flagged | Hit a gap | Reported clean | Controls flagged |
|---|---|---|---|---|
| My test, 50 mutants | 11 | 39 | 0 | 0/15 |
| Held-out, 47 mutants | 3 | 43 | 1 (X45, depends on index labels only) | 0/15 |

- **Overhead passes the kill line:** median 2.2x on a 500 x 8 panel and 2.1x on 5000 x 50 across eleven pandas operations (shift, rolling, expanding, ewm, cumsum, ranks, arithmetic). Worst case is `ffill` at about 15x on the small panel.
- **Coverage fails in practice.** 39 of 50 and 43 of 47 mutants escape through `.to_numpy()`, `resample`, `groupby` or similar. It is useful for pure-pandas feature code, and it localizes the first violating call site (`audit(..., trace=True)`), which the canary cannot. It is not a general checker.
- The first held-out run reported one silent miss (X34, a column selection made by tainted values returned plain labels). Version 2 raises a gap there; both runs are in `CLAIMS.csv` (`t.v1.*`, `t.v2.*`). The remaining silent miss, X45, depends on index labels, which taint does not track.

## Point-in-time autopsy of an existing factor pipeline

Target: [alpha-factor-research](https://github.com/Akshith-Gandham/alpha-factor-research) (five price and volume signals, sector neutral, IC-weighted, 2015 to 2024, live Wikipedia S&P 500 list). Its code is run unmodified except that signals are masked to index members at the ranking step.

![point-in-time autopsy](charts/alpha_pit_waterfall.png)

| Step | Sharpe (95% block-bootstrap CI) | Change |
|---|---|---|
| Full-sample `ic.mean()` weights | -1.07 (-1.68, -0.53) | |
| Repo as published, `ic.shift(1)` | -0.24 (-0.67, 0.24) | +0.84 (0.12, 1.60) |
| 5-day purge | -1.61 (-2.17, -1.16) | -1.38 (-1.82, -1.05) |
| PIT membership, published names only | -1.77 (-2.38, -1.27) | -0.16 (-0.41, 0.06) |
| plus recovered removed names | -1.25 (-1.82, -0.74) | +0.52 (0.31, 0.76) |

- **The main finding is the purge.** The label is the next 5 days of returns, so an IC for day s is only known at s+5. The repo's `shift(1)` still sees up to 4 days of returns that the portfolio is about to earn. Sharpe falls monotonically from lag 1 to lag 5 and is flat after, ending near the equal-weight result (-1.94). The repo's README attributes +34 points of annual return to "adaptive" IC weighting; under a proper purge that advantage is gone in this data. Mean IC of the combined alpha goes from +0.017 to -0.006.
- **The "full-sample" leak runs the other way.** Full-sample IC weights give a lower Sharpe than the repo's trailing version (+0.84 to move from one to the other). The widely expected inflation from `ic.mean()` is not what the data show here.
- **Survivorship is a bound, not a measurement.** Membership is rewound from a January 2025 Wikipedia revision (id 1267185833) using its change log. Free delisted returns do not exist, so only 88.7% of point-in-time member-days have prices (77.9% in 2015, 96.7% in 2024); bankrupt and acquired names are the ones missing. The recovered set is itself survivor-biased, which makes the +0.52 step suspect. Charging the missing names an annual return gap of -50% to +50% moves the final Sharpe between -0.94 and -1.57. The net sign of survivorship is not established.
- **Reproduction:** the repo's IC-weighted Sharpe reproduces at -0.236 (README -0.23); max drawdown is -44.6% (README -43.3%).
- **Filing-date lag.** The audited strategy has no fundamentals, so this layer is measured on an added factor (annual return on assets from SEC XBRL, median 54 days between period end and filing). Dating by filing instead of period end changes standalone Sharpe by -0.08 (-0.25, 0.08) and mean IC by -0.0023 (-0.004, -0.001); in the six-signal portfolio the change is indistinguishable from 0.
- Sector labels are current labels applied to history, and Wikipedia change dates may be announcement dates.

## Reproduce

```
uv venv --python 3.11 .venv && uv pip install --python .venv/Scripts/python.exe -e ".[dev,edgar]"
make test
make reproduce      # needs the cached price files and data/ built by scripts 03 to 06 (SEC fetch needs SEC_USER_AGENT set)
```

## Real open-source code

The canary, unchanged, was run on 81 indicator functions from `ta` and 8 signal functions from `je-suis-tm/quant-trading` (pre-registered, amendment 6). It found seven `ta` functions whose first few rows depend on the whole series (a `fill_value=series.mean()` pattern, and an `np.roll` wrap-around in KAMA), one documented forward-shift option, and one real look-ahead in a Shooting Star strategy that conditions entries on the next day's High and Close. The `ta` effects are confined to warm-up rows. The rest were clean in this audit, which is not proof. Details, reproducers and limits: [docs/REAL_WORLD.md](docs/REAL_WORLD.md).

Data under `data/` is not committed. Every number above is a row in `CLAIMS.csv`, checked by `scripts/verify_claims.py` against `results/*.json`, each with a run manifest (git SHA, dirty flag, data checksums, seeds). Run history: [results/RERUN_LOG.md](results/RERUN_LOG.md).

<details><summary>All verified claims</summary>

<!--CLAIMS-->
| id | claim | value | 95% interval |
|---|---|---|---|
| b.hybrid.hits | Pre-registered hybrid (static or canary or splitter): mutants detected of 50 | 50 |  |
| b.hybrid.recall | Pre-registered hybrid (static or canary or splitter): recall | 1 | 0.9287 to 1 |
| b.hybrid.fp | Pre-registered hybrid (static or canary or splitter): controls flagged of 15 | 2 |  |
| b.canary.hits | Canary: mutants detected of 50 | 47 |  |
| b.canary.recall | Canary: recall | 0.94 | 0.8378 to 0.9794 |
| b.canary.fp | Canary: controls flagged of 15 | 0 |  |
| b.static_ast.hits | Static AST: mutants detected of 50 | 30 |  |
| b.static_ast.recall | Static AST: recall | 0.6 | 0.4618 to 0.7239 |
| b.static_ast.fp | Static AST: controls flagged of 15 | 2 |  |
| b.canary_splitter.hits | Canary plus splitter (post hoc): mutants detected of 50 | 50 |  |
| b.canary_splitter.recall | Canary plus splitter (post hoc): recall | 1 | 0.9287 to 1 |
| b.canary_splitter.fp | Canary plus splitter (post hoc): controls flagged of 15 | 0 |  |
| b.truncation.hits | Truncation ablation: mutants detected of 50 | 49 |  |
| b.truncation.recall | Truncation ablation: recall | 0.98 | 0.895 to 0.9965 |
| b.truncation.fp | Truncation ablation: controls flagged of 15 | 1 |  |
| b.canary.classA | Canary hits in class A | 8 |  |
| b.static.classA | Static AST hits in class A | 3 |  |
| b.canary.classB | Canary hits in class B | 7 |  |
| b.static.classB | Static AST hits in class B | 4 |  |
| b.canary.classC | Canary hits in class C | 7 |  |
| b.static.classC | Static AST hits in class C | 6 |  |
| b.canary.classD | Canary hits in class D | 7 |  |
| b.static.classD | Static AST hits in class D | 6 |  |
| b.canary.classE | Canary hits in class E | 7 |  |
| b.static.classE | Static AST hits in class E | 2 |  |
| b.canary.classF | Canary hits in class F | 4 |  |
| b.static.classF | Static AST hits in class F | 7 |  |
| b.canary.classG | Canary hits in class G | 7 |  |
| b.static.classG | Static AST hits in class G | 2 |  |
| b.canary.median_s | Canary median audit seconds (16-worker pool) | 0.1684 |  |
| r.canary.mean_recall | Canary mean recall over 30 audit seeds | 0.9513 |  |
| r.canary.min_recall | Canary worst-seed recall | 0.92 |  |
| r.canary.max_recall | Canary best-seed recall | 0.98 |  |
| r.canary.classF | Canary mean per-case hit rate, class F | 0.681 |  |
| r.canary.fp | Canary max false positives over seeds | 0 |  |
| r.trunc.fp | Truncation mean false positives over seeds | 1 |  |
| r.static.strict | Static hits excluding label-shift-only hits in D and F | 18 |  |
| r.latency.median | Canary median seconds, single process | 0.05227 |  |
| a.A0_full_sample_ic.sharpe | Sharpe, full-sample IC weights | -1.072 | -1.676 to -0.5336 |
| a.A0_full_sample_ic.maxdd | Max drawdown, full-sample IC weights | -0.749 | -0.8903 to -0.5151 |
| a.A0_full_sample_ic.ic | Mean IC of combined alpha, full-sample IC weights | 0.01042 | -0.0003464 to 0.02042 |
| a.A1_repo_shift1.sharpe | Sharpe, repo IC.shift(1) | -0.2361 | -0.6688 to 0.2366 |
| a.A1_repo_shift1.maxdd | Max drawdown, repo IC.shift(1) | -0.446 | -0.7112 to -0.2102 |
| a.A1_repo_shift1.ic | Mean IC of combined alpha, repo IC.shift(1) | 0.01669 | 0.006454 to 0.02664 |
| a.A2_purge5.sharpe | Sharpe, 5-day purge | -1.614 | -2.171 to -1.155 |
| a.A2_purge5.maxdd | Max drawdown, 5-day purge | -0.9189 | -0.971 to -0.8152 |
| a.A2_purge5.ic | Mean IC of combined alpha, 5-day purge | -0.005842 | -0.01694 to 0.00427 |
| a.A3_pit_gate_published_names.sharpe | Sharpe, PIT gate on published names | -1.772 | -2.382 to -1.275 |
| a.A3_pit_gate_published_names.maxdd | Max drawdown, PIT gate on published names | -0.9383 | -0.9763 to -0.8579 |
| a.A3_pit_gate_published_names.ic | Mean IC of combined alpha, PIT gate on published names | -0.007428 | -0.01894 to 0.002945 |
| a.A4_pit_gate_plus_recovered.sharpe | Sharpe, PIT gate plus recovered names | -1.254 | -1.82 to -0.7379 |
| a.A4_pit_gate_plus_recovered.maxdd | Max drawdown, PIT gate plus recovered names | -0.8544 | -0.945 to -0.6866 |
| a.A4_pit_gate_plus_recovered.ic | Mean IC of combined alpha, PIT gate plus recovered names | -0.000903 | -0.01303 to 0.01075 |
| a.A_ew_control.sharpe | Sharpe, equal-weight control | -1.939 | -2.566 to -1.357 |
| a.A_ew_control.maxdd | Max drawdown, equal-weight control | -0.9688 | -0.9908 to -0.9055 |
| a.A_ew_control.ic | Mean IC of combined alpha, equal-weight control | -0.01135 | -0.02541 to 0.003942 |
| a.lag2.sharpe | Sharpe with IC lag 2 | -0.5967 | -1.041 to -0.1467 |
| a.lag3.sharpe | Sharpe with IC lag 3 | -0.9984 | -1.477 to -0.5545 |
| a.lag4.sharpe | Sharpe with IC lag 4 | -1.341 | -1.846 to -0.8844 |
| a.lag6.sharpe | Sharpe with IC lag 6 | -1.563 | -2.115 to -1.082 |
| a.lag8.sharpe | Sharpe with IC lag 8 | -1.572 | -2.115 to -1.112 |
| a.lag21.sharpe | Sharpe with IC lag 21 | -1.7 | -2.221 to -1.219 |
| a.d.A0_full_sample_ic->A1_repo_shift1.sharpe | Change in Sharpe, full-sample to shift(1) | 0.8361 | 0.1207 to 1.597 |
| a.d.A0_full_sample_ic->A1_repo_shift1.maxdd | Change in max drawdown, full-sample to shift(1) | 0.303 | -0.05091 to 0.5961 |
| a.d.A1_repo_shift1->A2_purge5.sharpe | Change in Sharpe, shift(1) to 5-day purge | -1.378 | -1.817 to -1.047 |
| a.d.A1_repo_shift1->A2_purge5.maxdd | Change in max drawdown, shift(1) to 5-day purge | -0.4729 | -0.672 to -0.2501 |
| a.d.A2_purge5->A3_pit_gate_published_names.sharpe | Change in Sharpe, purge to PIT gate published names | -0.158 | -0.4078 to 0.05887 |
| a.d.A2_purge5->A3_pit_gate_published_names.maxdd | Change in max drawdown, purge to PIT gate published names | -0.01942 | -0.06501 to 0.006601 |
| a.d.A3_pit_gate_published_names->A4_pit_gate_plus_recovered.sharpe | Change in Sharpe, adding recovered names | 0.5176 | 0.3093 to 0.759 |
| a.d.A3_pit_gate_published_names->A4_pit_gate_plus_recovered.maxdd | Change in max drawdown, adding recovered names | 0.08386 | 0.02594 to 0.188 |
| a.d.A0_full_sample_ic->A4_pit_gate_plus_recovered.sharpe | Change in Sharpe, all layers | -0.1819 | -0.8674 to 0.542 |
| a.d.A0_full_sample_ic->A4_pit_gate_plus_recovered.maxdd | Change in max drawdown, all layers | -0.1054 | -0.3585 to 0.1034 |
| a.repro.sharpe | Repo IC-weighted Sharpe as reproduced (README: -0.23) | -0.2361 |  |
| a.repro.maxdd | Repo IC-weighted max drawdown as reproduced (README: -0.433) | -0.446 |  |
| a.cov.total | Share of PIT member-days with a price | 0.8869 |  |
| a.cov.2015 | Share of PIT member-days with a price, 2015 | 0.7788 |  |
| a.cov.2024 | Share of PIT member-days with a price, 2024 | 0.9668 |  |
| a.fund.lag | Median days from fiscal period end to 10-K filing | 53 |  |
| a.fund.B_roa_standalone_pe->B_roa_standalone_fi.sharpe | Change in Sharpe, period-end dating to filing dating, standalone ROA factor | -0.08126 | -0.2496 to 0.07959 |
| a.fund.B_six_signal_purge5_pe->B_six_signal_purge5_fi.sharpe | Change in Sharpe, period-end dating to filing dating, six-signal portfolio | 0.01314 | -0.05279 to 0.07942 |
| h.static_ast.hits | Held-out: Static AST mutants detected of 47 | 21 |  |
| h.static_ast.recall | Held-out: Static AST recall | 0.4468 | 0.3141 to 0.5875 |
| h.static_ast.fp | Held-out: Static AST controls flagged of 15 | 6 |  |
| h.canary.hits | Held-out: Canary mutants detected of 47 | 40 |  |
| h.canary.recall | Held-out: Canary recall | 0.8511 | 0.7231 to 0.9259 |
| h.canary.fp | Held-out: Canary controls flagged of 15 | 0 |  |
| h.hybrid.hits | Held-out: Pre-registered hybrid mutants detected of 47 | 42 |  |
| h.hybrid.recall | Held-out: Pre-registered hybrid recall | 0.8936 | 0.7741 to 0.9537 |
| h.hybrid.fp | Held-out: Pre-registered hybrid controls flagged of 15 | 6 |  |
| h.truncation.hits | Held-out: Truncation mutants detected of 47 | 39 |  |
| h.truncation.recall | Held-out: Truncation recall | 0.8298 | 0.6986 to 0.9111 |
| h.truncation.fp | Held-out: Truncation controls flagged of 15 | 0 |  |
| h.canary_splitter.hits | Held-out: Canary plus splitter mutants detected of 47 | 40 |  |
| h.canary_splitter.recall | Held-out: Canary plus splitter recall | 0.8511 | 0.7231 to 0.9259 |
| h.canary_splitter.fp | Held-out: Canary plus splitter controls flagged of 15 | 0 |  |
| h.canary.classH | Held-out: canary hits in hard class H of 10 | 3 |  |
| h.r.canary.mean | Held-out: canary mean recall over 30 audit seeds | 0.8291 |  |
| h.r.canary.fp | Held-out: canary max false positives over 30 audit seeds | 0 |  |
| x.test.peekahead.hits | test: peekahead mutants detected | 50 |  |
| x.test.peekahead.recall | test: peekahead recall | 1 | 0.9287 to 1 |
| x.test.peekahead.fp | test: peekahead controls flagged | 1 |  |
| x.test.futureleak.hits | test: futureleak mutants detected | 49 |  |
| x.test.futureleak.recall | test: futureleak recall | 0.98 | 0.895 to 0.9965 |
| x.test.futureleak.fp | test: futureleak controls flagged | 1 |  |
| x.test.quant_backtest_guard.hits | test: quant_backtest_guard mutants detected | 13 |  |
| x.test.quant_backtest_guard.recall | test: quant_backtest_guard recall | 0.26 | 0.1587 to 0.3955 |
| x.test.quant_backtest_guard.fp | test: quant_backtest_guard controls flagged | 0 |  |
| x.test.qtype.hits | test: qtype mutants detected | 6 |  |
| x.test.qtype.recall | test: qtype recall | 0.12 | 0.0562 to 0.238 |
| x.test.qtype.fp | test: qtype controls flagged | 0 |  |
| x.heldout.peekahead.hits | heldout: peekahead mutants detected | 41 |  |
| x.heldout.peekahead.recall | heldout: peekahead recall | 0.8723 | 0.7483 to 0.9402 |
| x.heldout.peekahead.fp | heldout: peekahead controls flagged | 0 |  |
| x.heldout.futureleak.hits | heldout: futureleak mutants detected | 39 |  |
| x.heldout.futureleak.recall | heldout: futureleak recall | 0.8298 | 0.6986 to 0.9111 |
| x.heldout.futureleak.fp | heldout: futureleak controls flagged | 0 |  |
| x.heldout.quant_backtest_guard.hits | heldout: quant_backtest_guard mutants detected | 7 |  |
| x.heldout.quant_backtest_guard.recall | heldout: quant_backtest_guard recall | 0.1489 | 0.0741 to 0.2769 |
| x.heldout.quant_backtest_guard.fp | heldout: quant_backtest_guard controls flagged | 2 |  |
| x.heldout.qtype.hits | heldout: qtype mutants detected | 3 |  |
| x.heldout.qtype.recall | heldout: qtype recall | 0.06383 | 0.0219 to 0.1716 |
| x.heldout.qtype.fp | heldout: qtype controls flagged | 1 |  |
| t.v1.test.hits | Runtime taint v1, test: mutants flagged | 11 |  |
| t.v1.test.gap | Runtime taint v1, test: mutants hitting an unsupported operation | 39 |  |
| t.v1.test.silent | Runtime taint v1, test: mutants reported clean (silent misses) | 0 |  |
| t.v1.test.fp | Runtime taint v1, test: controls flagged | 0 |  |
| t.v2.test.hits | Runtime taint v2, test: mutants flagged | 11 |  |
| t.v2.test.gap | Runtime taint v2, test: mutants hitting an unsupported operation | 39 |  |
| t.v2.test.silent | Runtime taint v2, test: mutants reported clean (silent misses) | 0 |  |
| t.v2.test.fp | Runtime taint v2, test: controls flagged | 0 |  |
| t.v1.heldout.hits | Runtime taint v1, held-out: mutants flagged | 3 |  |
| t.v1.heldout.gap | Runtime taint v1, held-out: mutants hitting an unsupported operation | 43 |  |
| t.v1.heldout.silent | Runtime taint v1, held-out: mutants reported clean (silent misses) | 1 |  |
| t.v1.heldout.fp | Runtime taint v1, held-out: controls flagged | 0 |  |
| t.v2.heldout.hits | Runtime taint v2, held-out: mutants flagged | 3 |  |
| t.v2.heldout.gap | Runtime taint v2, held-out: mutants hitting an unsupported operation | 43 |  |
| t.v2.heldout.silent | Runtime taint v2, held-out: mutants reported clean (silent misses) | 1 |  |
| t.v2.heldout.fp | Runtime taint v2, held-out: controls flagged | 0 |  |
| t.overhead.small | Taint overhead, median over ops, 500x8 | 2.251 |  |
| t.overhead.large | Taint overhead, median over ops, 5000x50 | 2.292 |  |
| t.overhead.ffill | Taint overhead, ffill, 500x8 (worst op) | 14.86 |  |
| w.ta.funcs | ta: public indicator functions audited | 81 |  |
| w.ta.variants | ta: function/option variants audited | 166 |  |
| w.ta.flagged | ta: variants flagged by the canary | 14 |  |
| w.ta.errored | ta: variants that errored on every frame | 0 |  |
| w.qt.cases | quant-trading: signal functions audited | 8 |  |
| w.star.spy.removed | Shooting Star (relaxed params): SPY entries removed by changing only the next day's High | 13 |  |
| w.star.spy.entries | Shooting Star (relaxed params): SPY entries tested | 13 |  |
| w.star.aapl.removed | Shooting Star (relaxed params): AAPL entries removed by changing only the next day's High | 8 |  |
| w.star.aapl.entries | Shooting Star (relaxed params): AAPL entries tested | 8 |  |
<!--/CLAIMS-->

</details>
