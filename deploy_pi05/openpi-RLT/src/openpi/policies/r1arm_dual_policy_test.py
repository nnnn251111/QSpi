import dataclasses

import numpy as np
import pytest
import torch

from openpi import transforms
from openpi.policies import r1arm_dual_policy
from openpi.shared import normalize
from openpi.training import config


def _sample():
    return {
        "images": {
            "head_left": np.full((3, 8, 10), 0.25, dtype=np.float32),
            "wrist_left": torch.full((3, 8, 10), 0.5),
            "wrist_right": np.full((8, 10, 3), 200, dtype=np.uint8),
        },
        "state": np.arange(16, dtype=np.float32),
        "actions": np.arange(48, dtype=np.float32).reshape(3, 16),
        "prompt": "insert the fine tube",
    }


def test_three_camera_mapping():
    sample = _sample()
    encoded = r1arm_dual_policy.R1ArmDualInputs()(sample)
    for camera, value in (("base_0_rgb", 63), ("left_wrist_0_rgb", 127), ("right_wrist_0_rgb", 200)):
        assert encoded["image"][camera].shape == (8, 10, 3)
        assert encoded["image"][camera].dtype == np.uint8
        np.testing.assert_array_equal(encoded["image"][camera], value)
    assert all(encoded["image_mask"].values())
    assert encoded["prompt"] == sample["prompt"]


@pytest.mark.parametrize("config_name", ["pi05_r1arm_dual", "pi05_r1arm_dual_lora"])
def test_configured_delta_normalization_and_inverse(monkeypatch, tmp_path, config_name):
    train = config.get_config(config_name)
    monkeypatch.setattr(config, "ModelTransformFactory", lambda: lambda _: transforms.Group())
    factory = dataclasses.replace(train.data, repo_id="local/test_dual", root=str(tmp_path / "data"))
    data = factory.create(tmp_path, train.model)
    assert data.root == str(tmp_path / "data")
    assert data.prompt_from_task
    assert data.action_sequence_keys == ("action",)
    assert data.use_quantile_norm
    assert train.model.action_dim == 32
    assert train.model.action_horizon == 50
    assert train.model.pi05
    sample = _sample()
    recorded = sample["actions"].copy()
    encoded = transforms.compose(data.data_transforms.inputs)(sample)
    arm_indices = [*range(7), *range(8, 15)]
    np.testing.assert_allclose(
        encoded["actions"][:, arm_indices], recorded[:, arm_indices] - sample["state"][arm_indices]
    )
    np.testing.assert_array_equal(encoded["actions"][:, [7, 15]], recorded[:, [7, 15]])
    np.testing.assert_array_equal(sample["actions"], recorded)
    stats = {
        key: normalize.NormStats(mean=np.zeros(16), std=np.ones(16), q01=np.full(16, -40.0), q99=np.full(16, 60.0))
        for key in ("state", "actions")
    }
    encoded = transforms.Normalize(stats, use_quantiles=True)(encoded)
    encoded = transforms.PadStatesAndActions(32)(encoded)
    assert encoded["state"].shape == (32,)
    assert encoded["actions"].shape == (3, 32)
    np.testing.assert_array_equal(encoded["actions"][:, 16:], 0)
    decoded = transforms.Unnormalize(stats, use_quantiles=True)(encoded)
    decoded = transforms.compose(data.data_transforms.outputs)(decoded)
    assert decoded["actions"].shape == (3, 16)
    np.testing.assert_allclose(decoded["actions"], recorded, atol=1e-5)


@pytest.mark.parametrize("bad_stats", ["single_arm", "nan", "missing_quantiles"])
def test_reject_invalid_normalization_stats(monkeypatch, tmp_path, bad_stats):
    dim = 8 if bad_stats == "single_arm" else 16
    q01 = np.zeros(dim) if bad_stats != "missing_quantiles" else None
    q99 = np.ones(dim) if bad_stats != "missing_quantiles" else None
    mean = np.full(dim, np.nan if bad_stats == "nan" else 0.0)
    stats = {key: normalize.NormStats(mean=mean, std=np.ones(dim), q01=q01, q99=q99) for key in ("state", "actions")}
    normalize.save(tmp_path / "test_dual", stats)
    factory = config.LeRobotR1ArmDualDataConfig(
        repo_id="local/test_dual", assets=config.AssetsConfig(assets_dir=str(tmp_path), asset_id="test_dual")
    )
    with pytest.raises(ValueError, match="finite and 16-D"):
        factory.create(tmp_path, config.get_config("pi05_r1arm_dual_lora").model)
    # The normalization script must still be able to replace this invalid file.
    monkeypatch.setattr(config, "ModelTransformFactory", lambda: lambda _: transforms.Group())
    recompute = dataclasses.replace(factory, load_norm_stats=False)
    assert recompute.create(tmp_path, config.get_config("pi05_r1arm_dual_lora").model).norm_stats is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("state", np.zeros(8)),
        ("state", np.full(16, np.nan)),
        ("actions", np.zeros((50, 8))),
        ("actions", np.full((50, 16), np.inf)),
    ],
)
def test_reject_wrong_or_nonfinite_robot_vectors(field, value):
    sample = _sample()
    sample[field] = value
    with pytest.raises(ValueError, match="16"):
        r1arm_dual_policy.R1ArmDualInputs()(sample)


def test_absolute_action_mode(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ModelTransformFactory", lambda: lambda _: transforms.Group())
    factory = config.LeRobotR1ArmDualDataConfig(repo_id="local/test_dual", use_delta_joint_actions=False)
    data = factory.create(tmp_path, config.get_config("pi05_r1arm_dual").model)
    sample = _sample()
    encoded = transforms.compose(data.data_transforms.inputs)(sample)
    np.testing.assert_array_equal(encoded["actions"], sample["actions"])
