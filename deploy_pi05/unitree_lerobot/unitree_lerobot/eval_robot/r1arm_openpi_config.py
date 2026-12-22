"""Portable serving adapter for the user-specified pi05_r1arm_lora contract.

Prefer the original training checkout's registered configuration when available.
This fallback reconstructs its inference-relevant settings from the supplied
model configuration, camera mapping and seven-joint delta-action mask.
"""
from __future__ import annotations

from dataclasses import dataclass
import os

import numpy as np

if __package__:
    from .r1arm_pi05_contract import delta_action_mask
else:
    from r1arm_pi05_contract import delta_action_mask


@dataclass(frozen=True)
class R1ArmInputs:
    arm_mode: str = 'single'

    def __call__(self, data):
        images = data['images']
        head = np.asarray(images['head_left'])
        right_wrist = np.asarray(images['wrist_right'])
        image_items = [head, right_wrist]
        if self.arm_mode == 'dual':
            left_wrist = np.asarray(images['wrist_left'])
            image_items.append(left_wrist)
        for image in image_items:
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError('R1Arm OpenPI images must be RGB HWC uint8')
        if self.arm_mode == 'dual':
            image_map = {'base_0_rgb': head, 'left_wrist_0_rgb': left_wrist,
                         'right_wrist_0_rgb': right_wrist}
            image_mask = {key: np.True_ for key in image_map}
        else:
            image_map = {'base_0_rgb': head, 'right_wrist_0_rgb': right_wrist,
                         'left_wrist_0_rgb': np.zeros_like(head)}
            image_mask = {'base_0_rgb': np.True_, 'right_wrist_0_rgb': np.True_,
                          'left_wrist_0_rgb': np.False_}
        result = dict(
            state=np.asarray(data['state'], dtype=np.float32),
            image=image_map, image_mask=image_mask,
        )
        for key in ('prompt', 'actions'):
            if key in data:
                result[key] = data[key]
        return result


@dataclass(frozen=True)
class R1ArmOutputs:
    action_dim: int = 8

    def __call__(self, data):
        return {'actions': np.asarray(data['actions'])[..., :self.action_dim]}


@dataclass(frozen=True)
class LeRobotR1ArmDataConfig:
    repo_id: str
    arm_mode: str = 'single'

    def create(self, assets_dirs, model_config):
        from openpi.training import config
        from openpi import transforms
        # Dataset repacking is intentionally absent in serving: incoming keys
        # already are images.head_left, images.wrist_right, state and prompt.
        action_dim = 16 if self.arm_mode == 'dual' else 8
        data_transforms = transforms.Group(inputs=[R1ArmInputs(self.arm_mode)],
                                           outputs=[R1ArmOutputs(action_dim)])
        # The right gripper is dimension 7 and the left gripper is dimension
        # 15. Both are absolute model positions; only the 7 arm joints per side
        # are deltas. A contiguous 14-True mask incorrectly deltas right grip.
        mask = delta_action_mask(self.arm_mode)
        data_transforms = data_transforms.push(
            inputs=[transforms.DeltaActions(mask)], outputs=[transforms.AbsoluteActions(mask)],
        )
        return config.DataConfig(
            repo_id=self.repo_id, asset_id=self.repo_id, use_quantile_norm=True,
            data_transforms=data_transforms,
            model_transforms=config.ModelTransformFactory()(model_config),
            action_sequence_keys=('action',), prompt_from_task=True,
        )


def get_train_config(arm_mode='single', asset_id=None):
    from openpi.models.pi0_config import Pi0Config
    from openpi.training.config import TrainConfig
    model = Pi0Config(
        pi05=True, action_dim=32, action_horizon=50, discrete_state_input=True,
        paligemma_variant='gemma_2b_lora', action_expert_variant='gemma_300m_lora',
    )
    if arm_mode not in ('single', 'dual'):
        raise ValueError("arm_mode must be 'single' or 'dual'")
    if asset_id is None:
        default = 'local/red_apple_black_plate_dual_20261127' if arm_mode == 'dual' else 'local/tube_classification'
        asset_id = os.environ.get('R1ARM_LEROBOT_REPO', default)
    return TrainConfig(name='pi05_r1arm_dual_lora' if arm_mode == 'dual' else 'pi05_r1arm_lora',
                       model=model, data=LeRobotR1ArmDataConfig(asset_id, arm_mode))
