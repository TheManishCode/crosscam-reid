.PHONY: install test lint types gate bench api clean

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

bench:
	python -m reid.benchmark --identities 40 --seed 0

api:
	uvicorn reid.api:app --reload

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info
