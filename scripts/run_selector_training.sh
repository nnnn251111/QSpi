#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/outputs/mainline_20261214/selector_qwen3vl4b_lora_hard_eval"
BASELINE="$ROOT/outputs/mainline_20261214/selector_qwen3vl4b_lora/adapter-best"
PY="$ROOT/.venv-perception/bin/python"
DEPS="$ROOT/.experiment-deps/selector-wandb311:$ROOT/.experiment-deps/selector"
MODE="${1:-audit}"
shift || true
BENCH="$ROOT/outputs/mainline_20261214/selector_training_benchmark.json"

install_env() {
  [[ -x "$PY" ]] || { echo "Missing perception Python runtime: $PY" >&2; exit 2; }
  mkdir -p "$ROOT/.experiment-deps/selector" "$ROOT/.experiment-deps/selector-wandb311"
  PIP_TARGET="$ROOT/.experiment-deps/selector" pip install --disable-pip-version-check --no-deps 'peft==0.18.0'
  PIP_TARGET="$ROOT/.experiment-deps/selector-wandb311" pip install --disable-pip-version-check \
    --python-version 3.11 --implementation cp --abi cp311 --only-binary=:all: 'wandb==0.19.11'
}

case "$MODE" in
  install)
    install_env
    ;;
  prepare-evaluation)
    cd "$ROOT"
    PYTHONPATH="$DEPS:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" scripts/selector_splits.py
    ;;
  audit)
    [[ -x "$PY" ]] || { echo "Missing perception Python runtime: $PY" >&2; exit 2; }
    cd "$ROOT"
    PYTHONPATH="$DEPS:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" scripts/selector_training.py audit --output "$OUT"
    ;;
  teacher)
    [[ -x "$PY" ]] || { echo "Missing perception Python runtime: $PY" >&2; exit 2; }
    cd "$ROOT"
    export PYTHONPATH="$DEPS:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1
    for SHARD in 0 1; do
      CUDA_VISIBLE_DEVICES=0 "$PY" scripts/terminal_teacher_probe.py "$SHARD" --device cuda:0 "$@"
    done
    "$PY" scripts/summarize_terminal_teacher.py "$ROOT/outputs/mainline_20261214/terminal_teacher_apple"
    ;;
  reserve-teacher)
    [[ -x "$PY" ]] || { echo "Missing perception Python runtime: $PY" >&2; exit 2; }
    cd "$ROOT"
    export PYTHONPATH="$DEPS:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1
    for SHARD in 0 1; do
      CUDA_VISIBLE_DEVICES=0 "$PY" scripts/terminal_teacher_probe.py "$SHARD" --pool reserve --device cuda:0 "$@"
    done
    "$PY" scripts/summarize_terminal_teacher.py "$ROOT/outputs/mainline_20261214/terminal_teacher_reserve_apple"
    ;;
  benchmark)
    [[ -x "$PY" ]] || { echo "Missing perception Python runtime: $PY" >&2; exit 2; }
    cd "$ROOT"
    export PYTHONPATH="$DEPS:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 WANDB_MODE=offline
    exec "$PY" scripts/selector_training.py benchmark --model "$ROOT/models/Qwen3-VL-4B-Instruct" --output "$BENCH"
    ;;
  train)
    [[ -x "$PY" ]] || { echo "Missing perception Python runtime: $PY" >&2; exit 2; }
    [[ -d "$ROOT/models/Qwen3-VL-4B-Instruct" ]] || { echo "Missing Qwen3-VL-4B-Instruct weights" >&2; exit 2; }
    [[ -s "$BASELINE/adapter_model.safetensors" ]] || { echo "Missing baseline selector adapter: $BASELINE" >&2; exit 2; }
    cd "$ROOT"
    export PYTHONPATH="$DEPS:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 WANDB_MODE=offline
    export WANDB_DIR="$OUT/wandb" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
    AUDIT="$("$PY" scripts/selector_training.py audit --output "$OUT")"
    printf '%s\n' "$AUDIT"
    "$PY" -c 'import json,sys; sys.exit(0 if json.load(sys.stdin)["training_ready"] else 1)' <<< "$AUDIT" || {
      echo "Selector labels do not match the deployed SAM prompt; regenerate them before training." >&2
      exit 2
    }
    [[ -s "$BENCH" ]] || { echo "Run '$0 benchmark' before starting training." >&2; exit 2; }
    # The recorded single-GPU sweep showed the best throughput at batch 2 / 4 workers.
    BATCH=2
    WORKERS=4
    echo "Using measured throughput setting: per-device batch=$BATCH, workers=$WORKERS"
    if [[ -e "$OUT/adapter-best" ]]; then
      echo "A completed adapter already exists at $OUT/adapter-best; refusing to overwrite." >&2; exit 2
    fi
    mkdir -p "$OUT/wandb"
    RESUME=()
    CHECKPOINT="$(find "$OUT" -maxdepth 1 -type d -name 'checkpoint-*' -printf '%f\n' | sort -V | tail -1)"
    if [[ -n "$CHECKPOINT" ]]; then
      CHECKPOINT_PATH="$OUT/$CHECKPOINT"
      [[ -s "$CHECKPOINT_PATH/trainer_state.json" && -s "$CHECKPOINT_PATH/optimizer.pt" && -s "$CHECKPOINT_PATH/scheduler.pt" ]] || {
        echo "Latest checkpoint is incomplete: $CHECKPOINT_PATH" >&2; exit 2;
      }
      echo "Resuming from $CHECKPOINT_PATH"
      RESUME=(--resume-from-checkpoint "$CHECKPOINT_PATH")
    fi
    exec "$PY" -m torch.distributed.run --standalone --nproc_per_node=2 scripts/selector_training.py train \
      --output "$OUT" --adapter "$BASELINE" --workers "$WORKERS" --batch-size "$BATCH" --gradient-accumulation-steps 1 \
      --epochs 100 --early-stopping-patience 10 --learning-rate 5e-5 "${RESUME[@]}"
    ;;
  evaluate)
    [[ -x "$PY" ]] || { echo "Missing perception Python runtime: $PY" >&2; exit 2; }
    [[ -d "$OUT/adapter-best" ]] || { echo "Missing trained adapter: $OUT/adapter-best" >&2; exit 2; }
    cd "$ROOT"
    export PYTHONPATH="$DEPS:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 WANDB_MODE=offline
    exec "$PY" scripts/selector_training.py evaluate --model "$ROOT/models/Qwen3-VL-4B-Instruct" --adapter "$OUT/adapter-best" --output "$OUT/evaluation_rerun"
    ;;
  *)
    echo "Usage: $0 {install|prepare-evaluation|teacher [--resume]|reserve-teacher [--resume]|audit|benchmark|train|evaluate}" >&2
    exit 2
    ;;
esac
