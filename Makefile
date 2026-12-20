.PHONY: install test test-network lint format fetch

install:
	uv sync

test:
	uv run pytest

test-network:
	uv run pytest -m network

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

format:
	uv run ruff format src tests
	uv run ruff check --fix src tests

fetch:
	uv run iplan data fetch
