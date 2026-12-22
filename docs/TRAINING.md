# Training workflow

The raw demonstrations and all generated datasets/masks remain outside Git. The existing scripts retain the experiment layout under `outputs/mainline_20261214/` so the same code paths can be used without copying private assets.

## Prepare your own data

Set `QSPI_SOURCE_DATASET` and `QSPI_SELECTION` in `.env`; the split manifest must use the schema produced by the selection scripts. Obtain or train the selector adapter before generating policy inputs. The original 70 train / 10 policy-validation split is a historical recipe, not a bundled dataset.

```bash
bash scripts/mainline.sh prepare
bash scripts/mainline.sh stats --base /path/to/pi05_base/params
bash scripts/mainline.sh validate --base /path/to/pi05_base/params
```

Preparation checks frame/action integrity, episode split isolation and RGB preservation. Statistics use the training split. Do not train on a dataset lacking its READY/audit/contract artifacts.

## π0.5

```bash
bash scripts/mainline.sh plan --base /path/to/pi05_base/params
bash scripts/mainline.sh benchmark --base /path/to/pi05_base/params --benchmark-batches 8 12
bash scripts/mainline.sh train --base /path/to/pi05_base/params
```

The included mainline recipe is 100k steps, global batch 12 over two devices, with 16 workers. These are source-workspace settings; remeasure memory and throughput on your hardware. GPU benchmarks check for competing jobs. Training runs in the foreground; the user may place it inside tmux externally.

Evaluation requires a complete selected checkpoint:

```bash
bash scripts/mainline.sh evaluate --checkpoint /path/to/complete/step --output /path/to/new_eval.json
```

Offline action error is not task success. Select checkpoints with validation and later matched physical trials, not training loss alone.

## Selector

`selector_training.py`, `selector_splits.py`, terminal-teacher scripts and `run_selector_training.sh` contain the existing Qwen candidate-ID workflow. The current training launcher continues a baseline selector adapter and expects teacher records/split manifests; those artifacts and weights are not provided. Inspect its `audit` mode and document the source of your own baseline before starting. A base Qwen download alone does not satisfy that dependency.

The shipped selector launcher is retained as an experiment reproduction entry point, not advertised as training a complete selector from zero with no data. Future/terminal teacher information never becomes a live policy observation.
