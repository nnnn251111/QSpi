#!/usr/bin/env bash
set -euo pipefail
QSPI_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$QSPI_ROOT/src:$QSPI_ROOT/deploy_pi05/openpi-RLT/src:$QSPI_ROOT/deploy_pi05/openpi-RLT/packages/openpi-client/src:$QSPI_ROOT/deploy_pi05/vendor/lerobot_v21${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export WANDB_MODE=offline
export WANDB_DIR="${WANDB_DIR:-$QSPI_ROOT/outputs/mainline_20261214/training_100k/wandb}"
mode="${1:?Use prepare, stats, validate, benchmark, plan, train, frontend, serve, evaluate or render}"; shift
if [[ -f "$QSPI_ROOT/.env" ]]; then source "$QSPI_ROOT/.env"; fi
policy_python="${QSPI_POLICY_PYTHON:-$QSPI_ROOT/deploy_pi05/envs/policy/bin/python}"
perception_python="${QSPI_PERCEPTION_PYTHON:-$QSPI_ROOT/.venv-perception/bin/python}"
export LD_LIBRARY_PATH="$(dirname -- "$(dirname -- "$policy_python")")/lib:${LD_LIBRARY_PATH:-}"
cd "$QSPI_ROOT"
case "$mode" in
 prepare) exec "$perception_python" -m qspi.prepare \
   --dataset "${QSPI_SOURCE_DATASET:?Set QSPI_SOURCE_DATASET to your original RGB dataset}" \
   --selection "${QSPI_SELECTION:?Set QSPI_SELECTION to your episode-level split manifest}" \
   --output "$QSPI_ROOT/outputs/mainline_20261214/dataset_frozen_sam3_qwen4b_v1" "$@" ;;
 frontend) exec "$perception_python" -m qspi.frontend "$@" ;;
 stats) export JAX_PLATFORMS=cpu; exec "$policy_python" -m qspi.mainline_train "$mode" "$@" ;;
 train) mkdir -p "$WANDB_DIR"; exec "$policy_python" -m qspi.mainline_train "$mode" "$@" ;;
 validate|plan|benchmark) exec "$policy_python" -m qspi.mainline_train "$mode" "$@" ;;
 serve) exec "$policy_python" -m qspi.mainline_serve "$@" ;;
 evaluate) exec "$policy_python" -m qspi.mainline_eval "$@" ;;
 render) exec "$perception_python" -m qspi.render_deployment "$@" ;;
 *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
