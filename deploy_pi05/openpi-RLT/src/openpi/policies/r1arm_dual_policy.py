"""R1Arm dual arms: [right J1..J7, grip, left J1..J7, grip], three RGB cameras."""

import dataclasses

import numpy as np
import torch

import openpi.transforms as transforms

ACTION_DIM = 16
DELTA_JOINT_MASK = (True,) * 7 + (False,) + (True,) * 7 + (False,)
CAMERA_MAPPING = {
    "head_left": "base_0_rgb",
    "wrist_left": "left_wrist_0_rgb",
    "wrist_right": "right_wrist_0_rgb",
}


def _parse_image(image: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"Expected a single RGB image, got {image.shape}")
    if image.shape[0] == 3:
        image = image.transpose(1, 2, 0)
    if image.shape[-1] != 3:
        raise ValueError(f"Expected three RGB channels, got {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image * 255, 0, 255).astype(np.uint8)
    return image


@dataclasses.dataclass(frozen=True)
class R1ArmDualInputs(transforms.DataTransformFn):
    """Inference accepts images={head_left, wrist_left, wrist_right}, state=(16,), prompt."""

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["state"], dtype=np.float32)
        if state.shape != (ACTION_DIM,) or not np.isfinite(state).all():
            raise ValueError(f"Expected finite [right 7, grip, left 7, grip] state=(16,), got {state.shape}")
        result = {
            "state": state,
            "image": {model_key: _parse_image(data["images"][key]) for key, model_key in CAMERA_MAPPING.items()},
            "image_mask": dict.fromkeys(CAMERA_MAPPING.values(), np.True_),
        }
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[-1] != ACTION_DIM or not np.isfinite(actions).all():
                raise ValueError(f"Expected finite action chunk=(T, 16), got {actions.shape}")
            # DeltaActions operates in place; preserve the recorded absolute targets.
            result["actions"] = actions.copy()
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class R1ArmDualOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"])
        if actions.ndim < 2 or actions.shape[-1] < ACTION_DIM:
            raise ValueError(f"Expected action chunk with at least 16 dimensions, got {actions.shape}")
        return {"actions": actions[..., :ACTION_DIM]}
