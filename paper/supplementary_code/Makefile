PYTHON ?= python3

.PHONY: smoke figures clean

smoke:
	$(PYTHON) scripts/check_imports.py

figures:
	$(PYTHON) scripts/make_paper_figs.py

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
