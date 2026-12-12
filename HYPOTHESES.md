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
- Assignment: within each class, mutant ids sorted, alternating dev/test only until the dev quota is filled; fixed in `benchmarks/registry.py` by id, never by detector output.
- Synthetic panel: 500 days x 8 assets, seeded. Dev seed 0, test seed 1000.
- The test set is run once per hypothesis. Any rerun after a code change is listed in `results/RERUN_LOG.md` with the reason, and the first-run numbers stay reported.
- Controls and mutants are written by me, so recall here is not an independent measure of recall on arbitrary code. The README says so.

## H1a: detection benchmark (primary)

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
