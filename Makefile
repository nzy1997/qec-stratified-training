.PHONY: help install test check

PYTHON ?= python3

help:
	@echo "install  Install package and dev dependencies"
	@echo "test     Run pytest suite with coverage"
	@echo "check    Run bytecode compilation and tests"

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -m pytest --cov=qec_stratified_training --cov-report=term-missing

check:
	$(PYTHON) -m compileall -q src tests mirrorq_validator
	$(MAKE) test PYTHON=$(PYTHON)
