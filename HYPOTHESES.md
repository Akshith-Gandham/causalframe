# Pre-registered hypotheses

Written and committed before any benchmark or autopsy run. Anything added later is marked AMENDMENT with date and reason. Prior art is in `docs/PRIOR_ART.md`: the canary is a known method, so H1 is about measurement on a benchmark, not novelty.

## Definitions (frozen)

- Strategy: callable `f(data) -> output`. `data` is a time-indexed DataFrame. `output` has one row per input row.
- Leak: some output row `r` changes when input rows after `r` are changed (non-causal), or the pipeline fits/validates on information not available at the decision time (class F, G).
- Probes (original, see AMENDMENT 1 below for the added `gap` probe): `nan` (rows after cut set to NaN), `shock` (rows after cut multiplied by 1e3 and shifted by 1e9), `permute` (rows after cut shuffled). Default `K=8` cuts, seed fixed. Comparison `rtol=1e-9, atol=1e-12`, NaN equal to NaN.
- `truncate` (compare `f(data[:c+1])` with `f(data)[:c+1]`) is reported as an ablation, not part of the default detector, because CV and warm-up geometry make clean pipelines length dependent.
- Detectors scored: (1) `static_ast` (in-repo, follows calls to module-level helpers), (2) `canary` (default probes), (3) `hybrid` = flags if `static_ast` or `canary` flags, plus the sklearn splitter check on class F. The runtime taint layer is Stage 3 and is NOT part of "hybrid" in Stage 1.
- Mutant classes: A misaligned shift/offset, B backward fill or centered window, C full-sample statistics (scaler, PCA, hedge ratio, z-score), D target-derived feature, E resample / forward `merge_asof` / look-ahead alignment, F non-purged CV or fit-before-split, G universe selection and unlagged corporate-action style leaks.

## Data split (frozen before scoring)

- Corpus: 20 dev mutants + 6 dev controls (used to choose K, tolerances, AST rules), and 50 test mutants + 15 test controls (scored once).
- Assignment (corrected in AMENDMENT 3): within each class the first ids by number are dev (3 per class, 2 for G) and the rest are test; fixed in `benchmarks/registry.py` by id, never by detector output. Many test mutants are parametric variants of dev mutants and share helper code, so dev and test are not independent.
- Synthetic panel: 500 days x 8 assets, seeded. Dev seed 0, test seed 1000.
- The test set is run once per hypothesis. Any rerun after a code change is listed in `results/RERUN_LOG.md` with the reason, and the first-run numbers stay reported.
- Controls and mutants are written by me, so recall here is not an independent measure of recall on arbitrary code. The README says so.

## H1a: detection benchmark (primary; also called G1a in the task brief)

Claim: the hybrid detector reaches recall >= 92% over the 50 test mutants (Wilson 95% lower bound >= 84%) with <= 1 of 15 test controls flagged.

- Pass: both conditions hold.
- Fail: report recall, false positives, per-class table and root cause for each miss. No tuning on test.
- Note on power: a Wilson lower bound >= 84% at n=50 needs at least 48 of 50 detections.
- AMENDMENT 2026-12-12 (before any test run): the original note said 47 of 50. Wilson(47, 50) lower bound is 0.8378, which is below 0.84, so 48 of 50 is required.

## H1b: baselines (secondary, descriptive)

Prediction made now: `static_ast` recall is high on classes A and B (>= 80%) and below 50% on classes C-G taken together; the canary beats `static_ast` overall; `static_ast` flags no more than 2 of 15 controls. Reported with Wilson CIs. If `static_ast` beats the canary overall, that is reported as is.

## H1c: cost (secondary)

Canary audit with K=8 and 3 probes: median wall time < 0.5 s per strategy on the test panel (20 cores unused, single process). Reported as median and p95 over strategies.

## H2: AlphaFactorResearch point-in-time autopsy (descriptive)

Layers, each applied cumulatively in a fixed order and also one at a time:
1. Full-sample `ic.mean()` weights vs the repo's `shift(1)` trailing weights (already known leak; expected max drawdown about -97% to -43%).
2. `shift(1)` weights vs weights with a >= 5-day purge (forward return horizon is 5 days, so the repo's `shift(1)` still sees 4 days of future returns). New finding to be tested, no direction assumed beyond "purge lowers Sharpe".
3. Survivorship: live Wikipedia constituent list, plus the repo's >=80%-coverage filter and `ffill`. No historical membership or delisted returns are available for free. This layer is a bound under stated assumptions, labeled as a bound, never as a measurement.
4. Filing lag: the repo has no fundamental signal. A labeled earnings-yield factor is added from SEC `companyfacts`, built once with `period end` dating and once with `filed` dating (+1 trading day). This measures the lag effect on an added factor, not on the original strategy.

Outputs: change in Sharpe, mean IC, max drawdown per layer, circular block bootstrap 95% CIs (block length >= 10 days, B=2000). No pass threshold. Kill rule: if a layer cannot be computed without invented data, it is reported as a bound or N/A, not filled.

## H3: runtime taint (stretch, only after H1 and H2 are verified)

Kill criterion: overhead > 5x raw pandas on the benchmark panels, or large dispatch gaps. Then ship as opt-in debug mode and list the gaps.

## Multiple testing

H1a is the single primary hypothesis for Stage 1. H1b, H1c and H2 are descriptive with CIs; no p-value claims. Per-class recall rows are not tested individually.

## Amendments

- AMENDMENT 1, 2026-12-12, after dev run 1 and before any test run. Dev run 1 (`results/dev_run1.json`, seed 0, probes nan/shock/permute): canary recall 17/20, with both sparse-NaN fill leaks (B01 bfill, B03 interpolate) missed because a random cut rarely lands on a NaN row. Added probe `gap`: blank 3 rows ending at the cut, then compare `f(masked)` with `f(masked + shocked future)` on rows <= cut. Clean causal functions are unaffected by construction. The default probe list is now nan, shock, permute, gap. Dev run 1 stays reported. The static AST rule list was not changed after seeing dev results. Its dev false positives (label `shift(-h)` in K04, K06) are kept as a real limitation of static rules.
- Checked before scoring: `scripts/01_oracle.py` perturbs at every cut with three probes on a third seed (500). All 21 controls were clean. One mutant (B04) was not observably leaky and was rewritten before any detector scoring.
- AMENDMENT 2, 2026-12-12, after dev run 2 and before any test run. Dev run 2 (`results/dev_run2.json`): canary 19/20, hybrid 20/20 but 2 of 6 dev controls flagged, both by the static `NEG_SHIFT` rule on label construction (`shift(-h)` then lagged). The test controls contain the same pattern (K08, K19), so the pre-registered hybrid is expected to miss the false-positive half of G1a. The primary H1a verdict stays on the pre-registered hybrid (static or canary or splitter). Added a secondary, explicitly post-hoc variant `canary+splitter` (no static rules) to the same test run so the cost of the static component is visible. It does not replace the primary verdict.
- AMENDMENT 3, 2026-12-12, after the blind verification (STOP-2) and before any new scoring. Test set already run once (`results/test_run1.json`, commit 7d88ab0). Verdict recorded: H1a FAILS as pre-registered (hybrid recall 50/50, but 2 of 15 controls flagged, both by static `NEG_SHIFT` on label construction). `canary_splitter` is exploratory and post hoc; the canary part of it depends on the cut draw, and the splitter part is given the true CV object and horizon as input. `truncation` (49/50, 1/15 FP) is an ablation reported as such. Changes made in response to the audit, none of which alter any detector or corpus file:
  1. `scripts/08_robustness.py`: re-runs the canary and truncation on the same test cases and the same panel (seed 1000) over 30 audit seeds (different random cuts), single-process latency, and static recall scored two ways (all hits, and excluding bare `NEG_SHIFT` hits on classes D and F where the rule fires on label construction rather than on the leak). Logged in `results/RERUN_LOG.md` as a robustness analysis. First-run numbers remain the headline.
  2. Autopsy fundamentals factor: the earnings-yield factor mixed as-reported share counts with split-adjusted prices, which leaks future splits. Replaced by a price-free return on assets (annual NetIncomeLoss / Assets), same filed-vs-period-end dating test. The first version's results are not reported as a result.
  3. Autopsy: Sharpe now uses ddof=1 like the audited repo; the survivorship sensitivity grid is widened to +/-50% per year on missing names; the net survivorship sign is reported as not established.
  4. Known limits, not fixed, to be stated in the README: corpus written by the detector's author and probes double as the labeling oracle; no hidden-state, caching, or unseeded-random mutants (a nondeterministic function is reported as unknown, not clean or leaky); static baseline is a reimplementation, public linters were not run; sector labels are current labels applied historically; Wikipedia change dates may be announcement dates.
- AMENDMENT 4, 2026-12-12, written before any held-out case exists and before external tools are run. Follow-up to the audit, answering "is this the best that can be done?".
  - H4a, held-out corpus. About 45 mutants (classes A-G plus a hard class H: hidden state, caching, rare triggers, unseeded randomness, call-order dependence, leaks a perturbation test cannot see by design) and 15 controls are authored by a separate agent that is not shown `src/`, my corpus, results or this file. Frozen detectors (`static_ast`, `canary` default probes, splitter check using the `cv` metadata the author supplies, `hybrid`, `canary_splitter`, `truncation`) are scored once on it. No detector edits between authoring and scoring; any edit afterwards is a second run reported next to the first. Predictions: canary recall on the held-out set is lower than 94%, and class H is mostly missed by every perturbation detector; static recall stays below 60%. A canary recall of 90% or more on the non-H held-out mutants would contradict the claim that my corpus was easier than independent code.
  - H4b, external tools run as published, through adapters, on my dev and test splits and on the held-out set: `futureleak`, `peekahead`, `quant-backtest-guard`, `qtype`. Static tools see the function source plus the module-level helpers it calls (same courtesy as my AST baseline). No tuning of the tools; adapter limits are reported. No prediction beyond: the perturbation tools land within a few mutants of my canary on non-H classes.
  - H3 (runtime taint, `src/causalframe/taint.py`), kill criteria fixed now: (a) known-answer tests with exact lead on elementwise ops, shifts, rolling, expanding, cumsum, reductions, `bfill`, centered windows; (b) overhead measured against raw numpy/pandas on a 500 x 8 and a 5000 x 50 panel, kill if median slowdown above 5x on supported ops; (c) coverage: fraction of benchmark mutants that the taint layer flags, and the list of pandas operations that silently drop taint ("dispatch gaps"); a leak through an operation that drops taint is a miss, not a pass; (d) false positives on all controls. Taint is scored on my test split and the held-out set as one more column, and is not folded into `hybrid`.
- AMENDMENT 5, 2026-12-12, after the held-out scoring. Held-out and external results are in `results/heldout_run1.json`, `results/external_heldout.json`, `results/taint_heldout.json` (first runs, frozen corpus at commit a718a4b, panel seed 2000). Taint v1 had one silent miss on the held-out set (X34): a selection made by tainted values (`miss[miss <= median].index`) returns plain labels and drops taint. Taint v2 makes `.index` and `.columns` of such a selection raise `TaintGap`, and adds `.add/.sub/.mul/.div` rules. Taint v2 was run on dev, test and held-out after the fix; v1 numbers remain reported. No other detector was changed.
- VERDICTS for amendment 4, recorded after scoring. H4a: canary held-out recall 40/47 = 85.1% (below the predicted 94%, as predicted); class H 3/10 (mostly missed, as predicted); static 21/47 = 44.7% (below 60%, as predicted). The statement that my own corpus was easier than independent code is CONTRADICTED for non-H classes: canary 37/37 on non-H held-out mutants. H4b: peekahead 41/47, futureleak 39/47, canary 40/47, within a few mutants of each other on non-H classes as predicted; quant-backtest-guard 7/47, qtype 3/47. H3 (taint): (a) known-answer tests pass; (b) overhead median 2.2x and 2.1x, below the 5x kill line; (c) coverage 11/50 test and 3/47 held-out flagged, 39 and 43 gaps, one silent miss in v2 on held-out (X45, index-label dependence); (d) 0 false positives. The layer ships as an opt-in debug mode with the gaps documented.
- AMENDMENT 6, 2026-12-12, before any run on real-world code. Question: does the canary, unchanged, find look-ahead in public open-source indicator/signal code? No detector, probe or tolerance is changed for this run.
  - Corpus (fixed now): (R1) every public indicator function and class in `bukosabino/ta` at the cloned HEAD (`ta.trend`, `ta.momentum`, `ta.volatility`, `ta.volume`, `ta.others`), called with default arguments on OHLCV frames. (R2) `je-suis-tm/quant-trading` single-file strategies whose signal function takes a DataFrame and returns a DataFrame, where it runs without editing its logic. A function that cannot be called without editing its logic is listed as not run. Anything else I try is added to the report, not dropped.
  - Data: real daily OHLCV for SPY and AAPL, 2015 to 2024 (yfinance), plus a seeded synthetic random-walk OHLCV frame. A function is called leaky only if it flags on at least one real frame.
  - Probes: default (nan, shock, permute, gap), k=8 cuts, audit seeds 0 to 9. A flag on any seed counts, and the per-seed hit rate is reported.
  - Triage of every flag, fixed in advance: (a) DOCUMENTED, forward-looking by documented design or option (for example an Ichimoku `visual=True` shift); (b) REAL, undocumented dependence of a row on later rows, confirmed by a minimal reproducer (change one later input, an earlier output moves) and located in a source line; (c) ARTIFACT, anything caused by the harness (NaN-handling in my adapter, nondeterminism, shape change from dropping rows). Only (b) is called a finding. A (b) must be re-checked by hand and not rest on the canary alone.
  - Predictions: most functions are clean. Flags, if any, are more likely in functions with documented forward parts (Ichimoku, PSAR is causal but stateful) or with `fillna`/`bfill` options. If zero (b) findings, the report says "no undocumented leaks found in this corpus" and nothing broader. The canary has no false-negative guarantee on real code (held-out class H recall was 3/10), so "none found" is not "none exist".
- VERDICT for amendment 6, recorded after the run (`results/realworld_ta.json`, `results/realworld_qt.json`, triage in `results/triage_*.json`, `results/shooting_star_repro.json`). Deviation: synthetic frame dropped for run time; R2 ran on pandas 1.5.3. Flags: 14 of 166 `ta` variants (10 functions), 2 of 8 quant-trading functions. Triage: 1 documented (Ichimoku `visual=True`), 8 functions with real dependence (ta dpo, kst, kst_sig, trix, vortex pos and neg, kama, plus Shooting Star), 1 benign stale-column effect (Heikin-Ashi), 1 harness error under the NaN probe (RSI). The prediction "flags are more likely in functions with documented forward parts or fillna/bfill options" held for fillna and was partly wrong: the main cause was `fill_value=mean` and `np.roll`, not bfill. Not checked: whether the ta issues are known upstream.
