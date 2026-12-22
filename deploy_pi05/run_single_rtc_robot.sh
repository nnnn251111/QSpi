#!/usr/bin/env bash
set -euo pipefail
PI05_DEPLOY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PI05_DEPLOY_ROOT
source "$PI05_DEPLOY_ROOT/robot_env.sh"
: "${CHECKPOINT:?Set CHECKPOINT to the matching complete checkpoint}"
: "${ASSET_ID:?Set ASSET_ID to the matching checkpoint asset ID}"
exec "$ROBOT_PYTHON" "$DEPLOY_CODE/eval_r1_arm_pi05.py" \
  --mode execute --arm-mode single --chunk-mode rtc \
  --checkpoint "$CHECKPOINT" \
  --asset-id "$ASSET_ID" \
  --task 'pick up the small red apple and place it on the black plate' \
  --policy-host 127.0.0.1 --policy-port "${POLICY_PORT:-8000}" \
  --teleop-root "$R1ARM_TELEOP_ROOT" --sdk-root "$R1ARM_SDK_ROOT" --bridge-lib "$R1ARM_BRIDGE_LIB" \
  --calib "$CALIB_RIGHT" --port "$PORT_RIGHT" \
  --head-camera-spec "$HEAD_CAMERA_SPEC" --wrist-camera "${WRIST_CAMERA:?Set WRIST_CAMERA to your actual right wrist camera}" --wrist-fourcc MJPG \
  --frequency 30 --arm-rate 90 --kp 60 --kd 10 --gravity-ff \
  --execute-chunk-steps 10 --rtc-delay-steps 5 --rtc-prefix-horizon 20 \
  --request-timeout 1 --max-action-age 1 --action-timeout .5 \
  --no-show \
  --log-dir "$DEPLOY_ROOT/logs/rtc_single" "$@"
