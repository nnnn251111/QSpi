#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
test ! -e "$ROOT/.venv-perception" || { echo 'Perception environment already exists' >&2; exit 1; }
uv venv --python 3.11 "$ROOT/.venv-perception"
uv pip install --python "$ROOT/.venv-perception/bin/python" -r "$ROOT/requirements-perception.txt"
