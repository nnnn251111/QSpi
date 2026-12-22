"""QSpi training entry: dataset -> joint deltas -> pi0.5 LoRA, using the vendored trainer."""
import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

from qspi.contract import TASK, ORDER, write_json

ROOT = Path(__file__).resolve().parents[2]
OPENPI = ROOT / "deploy_pi05/openpi-RLT"
DEFAULT_DATASET = Path(os.environ.get("R1ARM_DUAL_DATASET_DIR", str(ROOT / "data/dual_rgb_v21")))
DEFAULT_REPO = "local/red_apple_black_plate_dual_20261127"
DEFAULT_BASE = Path(os.environ.get("R1ARM_PI05_BASE_CKPT", str(ROOT / "models/pi05_base/params")))


def file_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_options(args):
    if args.batch_size <= 0 or args.fsdp_devices <= 0 or args.batch_size % args.fsdp_devices:
        raise ValueError("batch-size must be positive and divisible by fsdp-devices")
    if args.steps <= args.warmup_steps or args.warmup_steps < 0:
        raise ValueError("steps must exceed nonnegative warmup-steps")
    if args.lr <= 0 or args.final_lr <= 0 or args.final_lr > args.lr:
        raise ValueError("Require 0 < final-lr <= lr")
    if args.num_workers < 0 or args.save_interval < 1:
        raise ValueError("num-workers must be >=0 and save-interval >=1")
    if len(Path(args.exp_name).parts) != 1 or args.exp_name in (".", ".."):
        raise ValueError("exp-name must be a single new directory name")
    if len(args.repo_id.split("/")) != 2 or any(x in ("", ".", "..") for x in args.repo_id.split("/")):
        raise ValueError("repo-id must be namespace/name")


def build_config(args):
    # Keep Arrow/Torch loading before model imports, as in the validated OpenPI stack.
    from openpi.training import data_loader
    from openpi.training import config
    from openpi.training.weight_loaders import CheckpointWeightLoader

    base = config.get_config("pi05_r1arm_dual_lora")
    return dataclasses.replace(base, exp_name=args.exp_name,
        data=dataclasses.replace(base.data, repo_id=args.repo_id, root=str(args.dataset.resolve())),
        weight_loader=CheckpointWeightLoader(str(args.base_params.resolve())),
        assets_base_dir=str(args.assets.resolve()), checkpoint_base_dir=str(args.checkpoints.resolve()),
        batch_size=args.batch_size, fsdp_devices=args.fsdp_devices, num_workers=args.num_workers,
        num_train_steps=args.steps, save_interval=args.save_interval, keep_period=args.save_interval,
        lr_schedule=dataclasses.replace(base.lr_schedule, warmup_steps=args.warmup_steps,
            peak_lr=args.lr, decay_steps=args.steps, decay_lr=args.final_lr),
        project_name=args.project, wandb_enabled=args.wandb, resume=args.resume, overwrite=False)


def describe(args, cfg):
    info_path = args.dataset / "meta/info.json"
    info = json.loads(info_path.read_text())
    if info["codebase_version"] != "v2.1" or info["fps"] != 30:
        raise ValueError("Expected the verified 30 Hz LeRobot v2.1 dataset")
    for key in ("observation.state", "action"):
        if info["features"][key]["shape"] != [16]:
            raise ValueError(f"{key} must be 16-D")
    from openpi.policies.r1arm_dual_policy import CAMERA_MAPPING
    expected_cameras = {f"observation.images.{key}" for key in CAMERA_MAPPING}
    if not expected_cameras.issubset(info["features"]):
        raise ValueError("Dataset must contain head_left/wrist_left/wrist_right")
    tasks = [json.loads(line)["task"] for line in (args.dataset / "meta/tasks.jsonl").read_text().splitlines() if line.strip()]
    if set(tasks) != {TASK}:
        raise ValueError("QSpi entry supports only the registered red-apple/black-plate task")
    return {"task": TASK, "state_action_order": ORDER, "input_mode": "original_rgb_preflight",
        "dataset": str(args.dataset.resolve()), "dataset_info_sha256": hashlib.sha256(info_path.read_bytes()).hexdigest(),
        "repo_id": args.repo_id, "base_params": str(args.base_params.resolve()),
        "config": cfg.name, "batch_size": cfg.batch_size, "fsdp_devices": cfg.fsdp_devices,
        "num_workers": cfg.num_workers, "steps": cfg.num_train_steps,
        "warmup_steps": args.warmup_steps, "peak_lr": args.lr, "final_lr": args.final_lr,
        "save_interval": cfg.save_interval, "action_horizon": cfg.model.action_horizon,
        "assets": str(cfg.assets_dirs), "checkpoint_dir": str(cfg.checkpoint_dir),
        "wandb": cfg.wandb_enabled, "project": cfg.project_name,
        "frozen_frontends": ["Qwen2.5-VL-3B-Instruct", "SAM3"],
        "policy_training": "OpenPI dual LoRA preset: Gemma+expert adapters; vision and projection weights trainable"}


def stats(cfg):
    from openpi.shared import normalize
    helper = file_module("qspi_compute_stats", OPENPI / "scripts/compute_norm_stats.py")
    data = dataclasses.replace(cfg.data, load_norm_stats=False).create(cfg.assets_dirs, cfg.model)
    destination = cfg.assets_dirs / data.repo_id
    if (destination / "norm_stats.json").exists():
        raise FileExistsError(f"Statistics already exist: {destination}; use a new asset directory for a new version")
    loader, batches = helper.create_torch_dataloader(data, cfg.model.action_horizon, 1,
                                                     cfg.model, cfg.num_workers, max_frames=None)
    values = {key: normalize.RunningStats() for key in ("state", "actions")}
    for batch in helper.tqdm.tqdm(loader, total=batches, desc="QSpi full-dataset statistics"):
        for key in values:
            values[key].update(np.asarray(batch[key]))
    normalize.save(destination, {key: value.get_statistics() for key, value in values.items()})


def validate_batch(cfg):
    from openpi import transforms
    from openpi.training import data_loader
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    if dc.norm_stats is None:
        raise ValueError("Compute statistics first")
    raw = data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
    prepared = data_loader.transform_dataset(raw, dc)
    restore = transforms.compose([transforms.Unnormalize(dc.norm_stats, use_quantiles=True), *dc.data_transforms.outputs])
    for index in sorted({0, len(raw) // 2, len(raw) - 1}):
        source, sample = raw[index], prepared[index]
        restored = restore({"state": sample["state"].copy(), "actions": sample["actions"].copy()})
        np.testing.assert_allclose(restored["actions"], np.asarray(source["action"]), rtol=1e-5, atol=2e-6)
    observation, actions = next(iter(data_loader.create_data_loader(cfg, num_batches=1)))
    if actions.shape != (cfg.batch_size, 50, 32) or not np.isfinite(np.asarray(actions)).all():
        raise ValueError("Invalid training action batch")
    if not all(np.asarray(mask).all() for mask in observation.image_masks.values()):
        raise ValueError("A camera is disabled")
    print(f"PASS real batch={actions.shape}; normalized/inverse absolute 16-D actions, cameras=3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "stats", "validate", "train"))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--base-params", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--assets", type=Path, default=OPENPI / "assets")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--fsdp-devices", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--final-lr", type=float, default=2.5e-6)
    parser.add_argument("--save-interval", type=int, default=2000)
    parser.add_argument("--project", default="QSpi_red_apple")
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    validate_options(args)
    cfg = build_config(args)
    record = describe(args, cfg)
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
    if args.mode == "plan":
        return
    if args.mode == "stats":
        stats(cfg)
    elif args.mode == "validate":
        validate_batch(cfg)
    else:
        import jax
        import subprocess
        if jax.default_backend() != "gpu" or jax.device_count() != args.fsdp_devices:
            raise ValueError("Select exactly fsdp-devices CUDA devices before training")
        processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
        others = {int(p.strip()) for p in processes.splitlines() if p.strip()} - {os.getpid()}
        if others:
            raise RuntimeError(f"Other GPU compute processes exist: {sorted(others)}; no tasks were stopped")
        if not (args.base_params / "_METADATA").is_file():
            raise ValueError("base-params must point to the local pi05 base params directory")
        if cfg.data.create(cfg.assets_dirs, cfg.model).norm_stats is None:
            raise ValueError("Missing normalization statistics")
        marker = cfg.checkpoint_dir.parent / (args.exp_name + ".qspi-launch.json")
        if args.resume:
            if not cfg.checkpoint_dir.is_dir() or not marker.is_file():
                raise ValueError("Resume requires this launch's checkpoint and manifest")
            previous = json.loads(marker.read_text())
            if previous != record:
                raise ValueError("Resume configuration differs from saved launch; reuse the exact original settings")
        else:
            if cfg.checkpoint_dir.exists() or marker.exists():
                raise FileExistsError("Choose a new experiment name; existing outputs are preserved")
            marker.parent.mkdir(parents=True, exist_ok=True)
            write_json(marker, record)
        print(f"GPU IDs={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')} output={cfg.checkpoint_dir}", flush=True)
        trainer = file_module("qspi_openpi_train", OPENPI / "scripts/train.py")
        import logging
        logging.basicConfig(level=logging.INFO)
        trainer.main(cfg)


if __name__ == "__main__":
    main()
