#!/usr/bin/env bash
# Lint and test. CI, `make check` and the Stop hook all run this.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo "uv is not installed: https://docs.astral.sh/uv/" >&2; exit 1; }

uv sync --locked
uv run ruff format --check .
uv run ruff check .
uv run pytest
