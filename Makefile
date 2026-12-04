.PHONY: install test lint ui serve connect-test

install:
	pip install -e ".[ssh,ui,dev]"

test:
	pytest -v

lint:
	ruff check chatdft server client tests

ui:
	streamlit run client/app.py

serve:
	uvicorn server.main:app --reload --port 8000

connect-test:
	python -m chatdft.cli connect test hoffman2
