"""Validate converted data through the configured dual-arm normalization and model transforms."""

import logging
from pathlib import Path

import numpy as np
import tyro

from openpi import transforms
from openpi.policies import r1arm_dual_policy
from openpi.training import config as training_config
from openpi.training import data_loader


def main(config_name: str = "pi05_r1arm_dual_lora", checkpoint_dir: Path | None = None) -> None:
    config = training_config.get_config(config_name)
    if not isinstance(config.data, training_config.LeRobotR1ArmDualDataConfig):
        raise ValueError("Select pi05_r1arm_dual or pi05_r1arm_dual_lora")
    data_config = config.data.create(config.assets_dirs, config.model)
    raw = data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    prepared = data_loader.transform_dataset(raw, data_config)
    restore = transforms.compose(
        [
            transforms.Unnormalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
        ]
    )
    indices = sorted({0, len(raw) // 2, len(raw) - 1})
    for index in indices:
        source = raw[index]
        sample = prepared[index]
        if sample["state"].shape != (32,) or sample["actions"].shape != (config.model.action_horizon, 32):
            raise ValueError(f"Unexpected model input dimensions at frame {index}")
        if not np.isfinite(sample["state"]).all() or not np.isfinite(sample["actions"]).all():
            raise ValueError(f"Nonfinite normalized values at frame {index}")
        if set(sample["image"]) != set(r1arm_dual_policy.CAMERA_MAPPING.values()):
            raise ValueError(f"Incorrect model camera mapping at frame {index}")
        if not all(sample["image_mask"].values()):
            raise ValueError(f"A camera is masked out at frame {index}")
        if not all(image.shape == (224, 224, 3) for image in sample["image"].values()):
            raise ValueError(f"Incorrect resized image shape at frame {index}")
        if not sample["tokenized_prompt_mask"].any():
            raise ValueError(f"Empty tokenized task prompt at frame {index}")
        decoded = restore({"state": sample["state"].copy(), "actions": sample["actions"].copy()})
        # This also checks the inference output order and both grippers after
        # inverse normalization, removal of padding and restoration of joint deltas.
        np.testing.assert_allclose(decoded["actions"], np.asarray(source["action"]), rtol=1e-5, atol=2e-6)
    # Use the same batching path as scripts/train.py, including the configured workers.
    loader = data_loader.create_data_loader(config, num_batches=1)
    observation, actions = next(iter(loader))
    if actions.shape != (config.batch_size, config.model.action_horizon, 32):
        raise ValueError(f"Incorrect training batch shape: {actions.shape}")
    if not np.isfinite(np.asarray(actions)).all():
        raise ValueError("Training batch contains nonfinite actions")
    if not all(np.asarray(mask).all() for mask in observation.image_masks.values()):
        raise ValueError("Training batch contains a masked camera")
    print(f"PASS: {config_name}, {len(raw)} frames, state=(32,), actions={actions.shape}, three cameras enabled")
    print("PASS: normalization -> inverse normalization -> absolute 16-D actions, including both grippers")
    if checkpoint_dir is not None:
        from openpi.policies import policy_config

        # The policy loader restores normalization from the checkpoint's assets.
        policy = policy_config.create_trained_policy(config, checkpoint_dir)
        source = raw[0]
        result = policy.infer(
            {
                "images": {key: source[f"observation.images.{key}"] for key in r1arm_dual_policy.CAMERA_MAPPING},
                "state": np.asarray(source["observation.state"]),
                "prompt": source["prompt"],
            }
        )
        if result["actions"].shape != (config.model.action_horizon, 16) or not np.isfinite(result["actions"]).all():
            raise ValueError("Restored checkpoint produced invalid dual-arm actions")
        print(f"PASS: restored checkpoint inference, absolute actions={result['actions'].shape}, all finite")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(main)
