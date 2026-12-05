# Run inside the conda env that holds the dependencies:  conda activate pyvista
PYTHON ?= python
DOCS_BUILD = docs/_build/html

.PHONY: test test-fast test-gpu docs docs-clean docs-open

test:            ## all tests that can run on this machine (GPU tests auto-skip)
	$(PYTHON) -m pytest

test-fast:       ## skip slow and validation tests
	$(PYTHON) -m pytest -m "not slow and not validation"

test-gpu:        ## only GPU / multi-GPU tests (run on a CUDA machine)
	$(PYTHON) -m pytest -m "gpu or multigpu"

docs:            ## build HTML docs; warnings are errors
	$(PYTHON) -m sphinx -W --keep-going -b html docs $(DOCS_BUILD)

docs-clean:
	rm -rf docs/_build docs/api/generated

docs-open: docs
	open $(DOCS_BUILD)/index.html
