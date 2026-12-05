.PHONY: install test lint run benchmark dashboard clean

PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
PIP ?= $(shell if [ -x .venv/bin/pip ]; then echo .venv/bin/pip; else echo pip3; fi)

install:
	@if [ ! -d .venv ]; then python3 -m venv .venv; fi
	@.venv/bin/pip install --upgrade pip
	@.venv/bin/pip install -r requirements.txt

lint:
	@PYTHONPATH=. $(PYTHON) -m ruff check src tests dashboard

test:
	@PYTHONPATH=. $(PYTHON) -m pytest -v

run:
	@MM_LOG_LEVEL=ERROR PYTHONPATH=. $(PYTHON) -m src.main run

benchmark:
	@MM_LOG_LEVEL=ERROR PYTHONPATH=. $(PYTHON) -m src.main benchmark --events 5000

dashboard:
	@PYTHONPATH=. $(PYTHON) -m streamlit run dashboard/app.py

clean:
	@rm -rf .pytest_cache .ruff_cache .hypothesis __pycache__ results/*.csv results/*.json
