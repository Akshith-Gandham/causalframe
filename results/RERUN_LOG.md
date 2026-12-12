# Run log

Runs on the test split (seed 1000), in order:

1. `results/test_run1.json`, commit 7d88ab0, clean tree. The headline benchmark run. Nothing about detectors or corpus changed afterwards.
2. `results/robustness.json`, after the blind audit (HYPOTHESES.md AMENDMENT 3). Same test cases and panel, 30 different audit seeds (random cuts) for the canary and truncation, plus single-process latency. No detector or corpus change. Reported as a robustness analysis; the first run stays the headline.

Dev runs (seed 0): `dev_run1.json` (probes nan, shock, permute), `dev_run2.json` (adds `gap`), `dev_run3.json` (adds `canary_splitter` column). Their manifests show a dirty tree because they were run before the commit that contains the code they used; the code is the one in the commit that follows each.

Corpus change before any detector scoring: B04 rewritten after the oracle showed it was not observably leaky (commit 24ce96e).
After the test run: no change to `benchmarks/`, `src/causalframe/canary.py`, `static_ast.py` or `sklearn_audit.py`.

Autopsy (`results/autopsy.json`): a first version used an earnings-yield factor that mixed as-reported share counts with split-adjusted prices (a look-ahead found by the blind audit). It was replaced by return on assets before the reported run; the first version's numbers are not used.
