PYTHON ?= python3
PYTHONPATH := src:.

.PHONY: help hygiene lint test experiments receipts verify evidence clean

help:
	@echo "Targets: hygiene, lint, test, experiments, receipts, evidence, verify, clean"

hygiene:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/check_repo_hygiene.py

lint:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/check_lint.py

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/run_tests.py --junit reports/junit.xml --coverage-json reports/coverage.json

experiments:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) experiments/run_all.py

receipts:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/collect_metrics.py
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/check_numbers.py

evidence:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/generate_evidence.py

verify: hygiene lint test
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/check_numbers.py

clean:
	rm -rf reports .pytest_cache .ruff_cache build dist *.egg-info
	find . -name "__pycache__" -type d -exec rm -rf {} +
