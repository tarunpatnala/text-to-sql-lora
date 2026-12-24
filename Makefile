.DEFAULT_GOAL := help
.PHONY: help setup train evaluate explainer serve check docker-build docker-run

help: ## Show this list
	@grep -hE '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "%-14s %s\n", $$1, $$2}'

setup: ## Install everything
	uv sync --locked

train: ## Fine-tune, then merge the adapter into the base model
	uv run python -m text_to_sql.train
	uv run python -m text_to_sql.merge

evaluate: ## Compare base and tuned on the test set and apply the quality gates
	uv run python -m text_to_sql.evaluate

explainer: ## Refresh the numbers in docs/explainer.html
	uv run python docs/trace.py

serve: ## Run the API on port 8763
	uv run uvicorn --factory text_to_sql.serve:create_app --port 8763 --no-access-log

check: ## Lint and test
	uv run ruff format --check .
	uv run ruff check .
	uv run pytest

docker-build: ## Build the server image
	docker build -t text-to-sql-lora .

docker-run: ## Run the image with the model mounted read-only
	docker run --rm --read-only --tmpfs /tmp --cap-drop ALL -p 127.0.0.1:8763:8000 -v "$(CURDIR)/artifacts/merged:/model:ro" text-to-sql-lora
