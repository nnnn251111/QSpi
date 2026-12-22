#!/usr/bin/env bash
export DEPLOY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="$(cd -- "$DEPLOY_ROOT/.." && pwd)"
if [[ -f "$PROJECT_ROOT/.env" ]]; then source "$PROJECT_ROOT/.env"; fi
export OPENPI_ROOT="${OPENPI_ROOT:-$DEPLOY_ROOT/openpi-RLT}"
export DEPLOY_CODE="$DEPLOY_ROOT/unitree_lerobot/unitree_lerobot/eval_robot"
export POLICY_PYTHON="${POLICY_PYTHON:-$DEPLOY_ROOT/envs/policy/bin/python}"
export ROBOT_PYTHON="${ROBOT_PYTHON:-$DEPLOY_ROOT/envs/robot/bin/python}"
export POLICY_ENV="$(dirname -- "$(dirname -- "$POLICY_PYTHON")")"
export ROBOT_ENV="$(dirname -- "$(dirname -- "$ROBOT_PYTHON")")"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$PROJECT_ROOT/.cache/openpi}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
