#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/deploy_env.sh"
: "${CHECKPOINT:?Set CHECKPOINT to a complete RGB single-arm checkpoint}"
: "${ASSET_ID:?Set ASSET_ID to the checkpoint normalization asset ID}"
export PYTHONPATH="$OPENPI_ROOT/src:$OPENPI_ROOT/packages/openpi-client/src:$DEPLOY_ROOT/vendor/lerobot_v21"
export LD_LIBRARY_PATH="$POLICY_ENV/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${PI05_GPU:-0}"
exec "$POLICY_PYTHON" "$DEPLOY_CODE/serve_r1arm_pi05.py" --arm-mode single   --checkpoint "$CHECKPOINT" --asset-id "$ASSET_ID" --rtc --host 127.0.0.1 --port "${POLICY_PORT:-8000}" "$@"
