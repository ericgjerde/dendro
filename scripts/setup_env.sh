#!/usr/bin/env bash
# Install the pinned CPython 3.15 environment with uv.
set -euo pipefail

cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
    printf 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/\n' >&2
    exit 1
fi

uv sync --locked --extra dev

printf '\nEnvironment ready. Activate it with:\n'
printf '  source .venv/bin/activate\n'
printf '\nCommon commands:\n'
printf '  uv run dendro --help\n'
printf '  uv run pytest -q\n'
