"""R1Arm single right arm: J1..J7, Dex1 gripper, head-left and right-wrist RGB."""

import dataclasses

import numpy as np
import torch

import openpi.transforms as transforms

ACTION_DIM = 8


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
class R1ArmInputs(transforms.DataTransformFn):
    """Inference uses images={head_left, wrist_right}, state=(8,), and prompt."""

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["state"], dtype=np.float32)
        if state.shape != (ACTION_DIM,):
            raise ValueError(f"Expected [J1..J7, gripper] state=(8,), got {state.shape}")
        head = _parse_image(data["images"]["head_left"])
        wrist = _parse_image(data["images"]["wrist_right"])
        result = {
            "state": state,
            "image": {
                "base_0_rgb": head,
                "left_wrist_0_rgb": np.zeros_like(head),
                "right_wrist_0_rgb": wrist,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.False_,
                "right_wrist_0_rgb": np.True_,
            },
        }
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[-1] != ACTION_DIM:
                raise ValueError(f"Expected action chunk=(T, 8), got {actions.shape}")
            # DeltaActions operates in place; preserve the recorded absolute actions.
            result["actions"] = actions.copy()
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class R1ArmOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[..., :ACTION_DIM]}
