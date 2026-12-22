#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_policy.sh"
exec "$QSPI_ROOT/.venv-perception/bin/python" -m qspi.run "$@"
