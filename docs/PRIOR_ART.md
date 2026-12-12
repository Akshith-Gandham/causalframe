# Prior art (Stage 0, 2026-12-12)

Method: web search plus page fetches of project READMEs and docs. I did not read source code, tests or benchmark files of any tool below. Items I could not read are listed as unverified.

## What exists

| Tool | Method | Scope | Evidence shown |
|---|---|---|---|
| freqtrade `lookahead-analysis` | Baseline backtest, then re-runs per entry/exit signal on single-pair sliced data; compares indicator columns and signals to baseline | freqtrade strategy classes only | No recall/FP numbers. Docs state false negatives (unverified signals), false positives (pairlist-dependent code, limit orders, FreqAI targets) |
| freqtrade `recursive-analysis` | Recomputes indicators under different `startup_candle_count`, compares last row | freqtrade indicators only | Targets recursive-formula instability, not leakage. Includes a "simple lookahead check" on indicators |
| `futureleak` (Ubaid0786) | Black-box truncation and perturbation per cut, horizon search, flags non-determinism separately | Callables on one time-ordered table | No mutant benchmark. Audit of 684 TA-library indicators, 10 flagged and hand-traced. 2 commits, 0 stars |
| `peekahead` (arielb57) | Black-box remove/spike/dip/noise/permute future rows, bisection to earliest leaking row, per-column attribution, horizon, Sharpe pricing | Callables on one table, optional pandas adapter | 24 hand-written leaky features, 240/240 flagged, 0/950 clean FPs. Author says corpus was written alongside the detector. Regex baseline caught 12/24 |
| `lookahead-bias-checker` (lovgolf) | Static AST rules LB001-LB007 plus a truncation helper | Python files; signal callables | Two examples only |
| `Tomsabay/quant-backtest-guard` | Static AST, 10 rules (negative shift, bfill, centered rolling, full-sample scaler, same-bar exec, zero cost, hardcoded universe, no OOS split, A-share rules) | Python files | None. 1 star, 6 commits |
| `qtype` (VernonOY) | Static AST, 5 rules | Python files | None |
| `traceguard` | Runtime validators on declared availability timestamps for LLM pipelines | LLM research pipelines | Not a perturbation tool. Provenance of model/prompt/data digests |
| arXiv 2607.04958 (Fonseca) | Type-and-effect system for "temporal non-interference"; undecidable in general, decidable on value-independent fragment | Formal pipeline calculus | Abstract claims an artifact catches planted leaks that differential and tiling detectors miss. Abstract has no numbers. Full text not read |

Unverified (page blocked or no hit): PyPI `backtest-audit`, `backtest-auditor`, `overfit-gauntlet`, `leakguard-mcp`. No leakage tooling found for qlib, vectorbt, backtrader, mlfinlab or skfolio. That is absence of search results, not proof of absence. No pandas taint/lineage tool for leakage turned up.

## Consequence for the plan's claims

- "Almost nobody builds this" is false for the canary. Truncation/perturbation black-box detection with bisection localization is already implemented by `futureleak` and `peekahead`, and described in practitioner posts. **Layer B is not novel.** U1 must say it reimplements a known method.
- Cell-level runtime taint (Layer A) found no direct precedent in my search. That is a weak claim: I searched a handful of queries. Say "I did not find one", never "none exists".
- The formal side has a 2026 paper. Cite it; do not claim the framing.

## What U1 can honestly add

1. A **benchmark**: about 50 seeded leak mutants in 7 classes, 15 deliberately tricky clean controls, split into dev and test, with Wilson CIs, scored for a static baseline, a canary, and a hybrid. Existing tools have either no benchmark or a 24-feature corpus written with the detector. This is the differentiator.
2. **Leakage that single-table callables cannot see**: purge/embargo in CV splitters and fit-before-split in sklearn pipelines (Class F), which `futureleak` lists as out of scope and the others do not mention.
3. **Panel and cross-sectional leaks** (global scaler across dates, cross-date ranking) via perturbation of a panel, where `futureleak` audits one row per step.
4. A **point-in-time autopsy** of one real pipeline with decomposed Sharpe/IC/drawdown changes and honest bounds.

## What U1 does NOT add

- No new detection principle for black-box callables.
- No proof of causality. A clean canary report covers one dataset, finite cuts and the chosen perturbations.
- No coverage of leaks that do not change past outputs (survivorship, restated data, label leakage outside the function) beyond what the autopsy measures by hand.
- Runtime taint, if built, is a debug mode with dispatch gaps. It is not a sound checker.

## Wording rules for the README

- Say "canary (truncation/perturbation, as in freqtrade lookahead-analysis, futureleak, peekahead)". Never "novel".
- Differentiate on the benchmark with CIs, the sklearn/CV and panel coverage, and the autopsy.
- Compare against a baseline that includes `peekahead`/`futureleak`-style perturbation if installable, not only a static linter, or state plainly that I did not run them.
- State that benchmark mutants are my own and therefore not an independent measure of recall on arbitrary code.
