import numpy as np
import pytest

from openpi import transforms
from openpi.policies import r1arm_policy
from openpi.training import config


def _sample():
    return {
        "images": {
            "head_left": np.full((3, 8, 10), 0.25, dtype=np.float32),
            "wrist_right": np.full((8, 10, 3), 127, dtype=np.uint8),
        },
        "state": np.arange(8, dtype=np.float32),
        "actions": np.arange(16, dtype=np.float32).reshape(2, 8),
        "prompt": "Pick up the carrot and put it on the plate",
    }


def test_camera_mapping_and_missing_left_wrist():
    sample = _sample()
    result = r1arm_policy.R1ArmInputs()(sample)
    assert result["image"]["base_0_rgb"].shape == (8, 10, 3)
    assert result["image"]["base_0_rgb"].dtype == np.uint8
    np.testing.assert_array_equal(result["image"]["right_wrist_0_rgb"], sample["images"]["wrist_right"])
    assert not result["image"]["left_wrist_0_rgb"].any()
    assert result["image_mask"] == {"base_0_rgb": True, "left_wrist_0_rgb": False, "right_wrist_0_rgb": True}
    assert result["prompt"] == sample["prompt"]


def test_seven_joint_delta_and_gripper_round_trip(monkeypatch, tmp_path):
    sample = _sample()
    recorded = sample["actions"].copy()
    train_config = config.get_config("pi05_r1arm")
    # Test the configured robot transforms without downloading a tokenizer.
    monkeypatch.setattr(config, "ModelTransformFactory", lambda: lambda _: transforms.Group())
    data_config = train_config.data.create(tmp_path, train_config.model)
    encoded = transforms.compose(data_config.data_transforms.inputs)(sample)
    np.testing.assert_allclose(encoded["actions"][:, :7], recorded[:, :7] - sample["state"][:7])
    np.testing.assert_array_equal(encoded["actions"][:, 7], recorded[:, 7])
    np.testing.assert_array_equal(sample["actions"], recorded)
    padded = transforms.PadStatesAndActions(train_config.model.action_dim)(encoded)
    result = transforms.compose(data_config.data_transforms.outputs)(padded)
    assert result["actions"].shape == (2, 8)
    np.testing.assert_allclose(result["actions"], recorded)


@pytest.mark.parametrize(("field", "value"), [("state", np.zeros(7)), ("actions", np.zeros((50, 7)))])
def test_reject_wrong_robot_dimensions(field, value):
    sample = _sample()
    sample[field] = value
    with pytest.raises(ValueError, match="8"):
        r1arm_policy.R1ArmInputs()(sample)
