.PHONY: install lint test run ingest

install:
	python -m pip install --upgrade pip
	pip install -r requirements.txt

lint:
	ruff check app scripts tests

test:
	pytest -q

run:
	python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

ingest:
	python scripts/ingest.py --docs-path data/docs
