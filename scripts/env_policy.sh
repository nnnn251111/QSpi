#!/usr/bin/env bash
QSPI_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$QSPI_ROOT/.env" ]]; then source "$QSPI_ROOT/.env"; fi
export QSPI_ROOT
export PYTHONPATH="$QSPI_ROOT/src:$QSPI_ROOT/deploy_pi05/openpi-RLT/src:$QSPI_ROOT/deploy_pi05/openpi-RLT/packages/openpi-client/src:$QSPI_ROOT/deploy_pi05/vendor/lerobot_v21${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false TOKENIZERS_PARALLELISM=false
export R1ARM_DUAL_DATASET_DIR="${R1ARM_DUAL_DATASET_DIR:-$QSPI_ROOT/data/dual_rgb_v21}"
export R1ARM_DUAL_LEROBOT_REPO="${R1ARM_DUAL_LEROBOT_REPO:-local/red_apple_black_plate_dual_20261127}"
export R1ARM_PI05_BASE_CKPT="${R1ARM_PI05_BASE_CKPT:-$QSPI_ROOT/models/pi05_base/params}"
