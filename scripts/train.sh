#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_policy.sh"
MODE="${1:-}"
if [ -z "$MODE" ]; then
    echo 'Usage: bash scripts/train.sh plan|stats|validate|train [qspi.train options]'; exit 2
fi
shift
if [ "$MODE" != train ]; then
    export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu
else
    unset JAX_PLATFORMS
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
    export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"
fi
cd "$QSPI_ROOT"
exec python -u -m qspi.train "$MODE" \
    --exp-name "${EXP_NAME:-qspi_red_apple}" \
    --dataset "$R1ARM_DUAL_DATASET_DIR" --repo-id "$R1ARM_DUAL_LEROBOT_REPO" \
    --base-params "$R1ARM_PI05_BASE_CKPT" \
    --batch-size "${BATCH_SIZE:-16}" --steps "${STEPS:-30000}" "$@"
