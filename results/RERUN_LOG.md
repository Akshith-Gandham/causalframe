# Run log

Runs on the test split (seed 1000), in order:

1. `results/test_run1.json`, commit 7d88ab0, clean tree. The headline benchmark run. Nothing about detectors or corpus changed afterwards.
2. `results/robustness.json`, after the blind audit (HYPOTHESES.md AMENDMENT 3). Same test cases and panel, 30 different audit seeds (random cuts) for the canary and truncation, plus single-process latency. No detector or corpus change. Reported as a robustness analysis; the first run stays the headline.

Dev runs (seed 0): `dev_run1.json` (probes nan, shock, permute), `dev_run2.json` (adds `gap`), `dev_run3.json` (adds `canary_splitter` column). Their manifests show a dirty tree because they were run before the commit that contains the code they used; the code is the one in the commit that follows each.

Corpus change before any detector scoring: B04 rewritten after the oracle showed it was not observably leaky (commit 24ce96e).
After the test run: no change to `benchmarks/`, `src/causalframe/canary.py`, `static_ast.py` or `sklearn_audit.py`.

Autopsy (`results/autopsy.json`): a first version used an earnings-yield factor that mixed as-reported share counts with split-adjusted prices (a look-ahead found by the blind audit). It was replaced by return on assets before the reported run; the first version's numbers are not used.

Follow-up (HYPOTHESES.md amendments 4 and 5):
3. `benchmarks/heldout/` (62 cases) authored by a separate agent with no view of detector code or results; frozen at commit a718a4b before any scoring. Scored once each: `heldout_run1.json` (static, canary, truncation, splitter, hybrid, canary+splitter), `external_heldout.json`, `taint_heldout.json`. Panel seed 2000, chosen before authoring.
4. External tools on dev and test: `external_dev.json`, `external_test.json`, each run once (tool commits recorded in the manifests).
5. Taint v1 on dev, test, held-out (`taint_*.json`); taint v2 (guard on labels of tainted selections, `.add/.sub/.mul/.div` rules) rerun on all three (`taint2_*.json`) after the X34 silent miss. v1 numbers stay reported.
6. `robustness_heldout.json`: 30 audit seeds on the held-out set, no detector change.
7. External tools on test and held-out rerun on a clean tree for provenance (first runs had dirty manifests); counts identical.

Real-world run (HYPOTHESES.md amendment 6):
8. `realworld_ta.json` (ta at a890410, pandas 3 venv), `realworld_qt.json` (pandas 1.5.3 venv `.venv-legacy`), `triage_ta.json`, `triage_qt.json`, `shooting_star_repro.json`. One run each. A first 3-seed smoke run of the ta script was stopped partway and discarded.
