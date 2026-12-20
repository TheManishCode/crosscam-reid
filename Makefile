.PHONY: install test lint types gate gate-ci bench api clean

install:
	pip install -e ".[dev,api]"

test:
	python -m pytest -q

lint:
	ruff check .
	ruff format --check .

types:
	mypy

gate: lint types test
	@echo "gate green"

# The gate with the versions CI uses, in a throwaway environment. The plain `gate` target measures this machine; this
# one measures the code. When they disagree, this one is right.
gate-ci:
	rm -rf .gate-venv
	python3 -m venv .gate-venv
	.gate-venv/bin/pip install --quiet --upgrade pip
	.gate-venv/bin/pip install --quiet -e ".[dev,api]" -r requirements-gate.txt
	.gate-venv/bin/ruff check .
	.gate-venv/bin/ruff format --check .
	.gate-venv/bin/mypy
	.gate-venv/bin/python -m pytest -q

bench:
	python -m reid.benchmark --identities 40 --seed 0

api:
	uvicorn reid.api:app --reload

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info .gate-venv
