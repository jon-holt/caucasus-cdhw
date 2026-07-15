# Convenience targets for the Caucasus CDHW pipeline.
# Use a venv/conda env first (see README). PY points at the active interpreter.
PY ?= python
NBDIR := notebooks
NB := $(sort $(wildcard $(NBDIR)/*.ipynb))

.PHONY: help install install-full test notebooks clean-outputs lint pipeline

help:
	@echo "Targets:"
	@echo "  install       pip install core deps + package (editable)"
	@echo "  install-full  install everything incl. CDS/torch/cartopy extras"
	@echo "  test          run the unit test suite (incl. leakage firewall)"
	@echo "  notebooks     execute every notebook in order, in place"
	@echo "  pipeline      run the full analysis via the CLI (synthetic mode)"
	@echo "  lint          ruff check src/ tests/"
	@echo "  clean-outputs remove generated figures/tables/models/predictions"

install:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

install-full:
	$(PY) -m pip install -r requirements-full.txt
	$(PY) -m pip install -e ".[all]"

test:
	$(PY) -m pytest

# Execute notebooks sequentially; fail loudly on the first error.
notebooks:
	@for nb in $(NB); do \
		echo "=== Executing $$nb ==="; \
		$(PY) -m jupyter nbconvert --to notebook --execute --inplace \
			--ExecutePreprocessor.timeout=1800 "$$nb" || exit 1; \
	done

pipeline:
	$(PY) -m caucasus_cdhw.pipeline --config configs/default.yaml

lint:
	$(PY) -m ruff check src tests

clean-outputs:
	find outputs -type f ! -name '.gitkeep' -delete
	find data/synthetic data/interim data/zarr data/features -type f ! -name '.gitkeep' -delete
