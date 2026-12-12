PY = .venv/Scripts/python -u

.PHONY: lint typecheck test verify oracle benchmark autopsy robustness charts claims reproduce

lint:
	$(PY) -m ruff check .

typecheck:
	$(PY) -m mypy

test:
	$(PY) -m pytest tests -q

verify:
	$(PY) scripts/verify_claims.py

oracle:
	PYTHONPATH=. $(PY) scripts/01_oracle.py --out results/oracle.json

benchmark:
	PYTHONPATH=. $(PY) scripts/02_benchmark.py --split test --seed 1000 --out results/test_run1.json

robustness:
	PYTHONPATH=. $(PY) scripts/08_robustness.py --out results/robustness.json

autopsy:
	$(PY) scripts/07_autopsy.py --out results/autopsy.json

charts:
	$(PY) scripts/09_plots.py

claims:
	$(PY) scripts/10_make_claims.py

reproduce: test oracle benchmark robustness autopsy charts claims verify
