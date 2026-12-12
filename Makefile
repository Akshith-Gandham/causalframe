PY = .venv/Scripts/python -u

.PHONY: lint typecheck test verify

lint:
	$(PY) -m ruff check .

typecheck:
	$(PY) -m mypy

test:
	$(PY) -m pytest tests -q

verify:
	$(PY) scripts/verify_claims.py
