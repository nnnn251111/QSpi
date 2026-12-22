"""Checkpoint and wire contract shared by the R1Arm OpenPI server/client."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

ARM_JOINT_NAMES = ('J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'J7', 'dex1_gripper_joint')
JOINT_NAMES = ARM_JOINT_NAMES
DUAL_JOINT_NAMES = (*ARM_JOINT_NAMES, *(f'left_{name}' for name in ARM_JOINT_NAMES))
PROMPT = 'pick up the small red apple and place it on the black plate'
CONFIG_NAME = 'pi05_r1arm_lora'
DUAL_CONFIG_NAME = 'pi05_r1arm_dual_lora'
HORIZON = 50
SINGLE_CAMERA_MAP = {'head_left': 'base_0_rgb', 'wrist_right': 'right_wrist_0_rgb'}
DUAL_CAMERA_MAP = {'head_left': 'base_0_rgb', 'wrist_left': 'left_wrist_0_rgb', 'wrist_right': 'right_wrist_0_rgb'}
CAMERA_MAP = SINGLE_CAMERA_MAP
SINGLE_DELTA_ACTION_MASK = (True, True, True, True, True, True, True, False)
DUAL_DELTA_ACTION_MASK = (*SINGLE_DELTA_ACTION_MASK, *SINGLE_DELTA_ACTION_MASK)


def contract_spec(arm_mode):
    if arm_mode == 'single':
        return CONFIG_NAME, JOINT_NAMES, SINGLE_CAMERA_MAP, 8
    if arm_mode == 'dual':
        return DUAL_CONFIG_NAME, DUAL_JOINT_NAMES, DUAL_CAMERA_MAP, 16
    raise ValueError("arm_mode must be 'single' or 'dual'")


def delta_action_mask(arm_mode):
    if arm_mode == 'single':
        return SINGLE_DELTA_ACTION_MASK
    if arm_mode == 'dual':
        return DUAL_DELTA_ACTION_MASK
    raise ValueError("arm_mode must be 'single' or 'dual'")


def resolve_checkpoint(path):
    root = Path(path).expanduser().resolve()
    def complete(p):
        return (p / 'params/_METADATA').is_file() and (p / 'params/manifest.ocdbt').is_file()
    if complete(root):
        return root
    candidates = sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdecimal() and complete(p)),
                        key=lambda p: int(p.name)) if root.is_dir() else []
    if not candidates:
        raise FileNotFoundError(f'No OpenPI Orbax params checkpoint found under {root}')
    return candidates[-1]


def load_contract(path, asset_id=None, arm_mode='single'):
    config_name, joint_names, camera_map, action_dim = contract_spec(arm_mode)
    checkpoint = resolve_checkpoint(path)
    asset_id = asset_id or os.environ.get('R1ARM_LEROBOT_REPO', 'local/tube_classification')
    asset_path = Path(asset_id)
    if asset_path.is_absolute() or '..' in asset_path.parts:
        raise ValueError('asset_id must be a relative checkpoint asset identifier')
    norm_path = checkpoint / 'assets' / asset_path / 'norm_stats.json'
    payload = json.loads(norm_path.read_text())['norm_stats']
    for name in ('state', 'actions'):
        for key in ('mean', 'std', 'q01', 'q99'):
            values = np.asarray(payload[name][key], dtype=np.float64)
            if values.shape != (action_dim,) or not np.isfinite(values).all():
                raise ValueError(f'{name}.{key} must contain {action_dim} finite values for {arm_mode} weights')
        if np.any(np.asarray(payload[name]['q01']) > np.asarray(payload[name]['q99'])):
            raise ValueError(f'{name} quantiles are reversed')
        if np.any(np.asarray(payload[name]['std']) < 0):
            raise ValueError(f'{name} standard deviations cannot be negative')
    digest = hashlib.sha256()
    for p in (norm_path, checkpoint / 'params/_METADATA', checkpoint / 'params/manifest.ocdbt'):
        digest.update(p.read_bytes())
    contract = dict(
        version=2, policy_type='pi05', train_config=config_name, checkpoint_step=checkpoint.name,
        checkpoint_fingerprint=digest.hexdigest(), asset_id=asset_id, joint_names=list(joint_names),
        camera_map=camera_map, action_horizon=HORIZON, action_dim=action_dim,
        delta_action_mask=list(delta_action_mask(arm_mode)),
        action_space='absolute_model', prompt=PROMPT,
    )
    return checkpoint, payload, contract


def validate_server_metadata(metadata, expected):
    actual = metadata.get('r1arm_contract')
    if not isinstance(actual, dict):
        raise ValueError('Server has no R1Arm contract; start serve_r1arm_pi05.py with the matching checkpoint')
    for key in ('version', 'policy_type', 'train_config', 'checkpoint_fingerprint', 'asset_id',
                'joint_names', 'camera_map', 'action_horizon', 'action_dim', 'action_space', 'delta_action_mask'):
        if actual.get(key) != expected[key]:
            raise ValueError(f'Pi0.5 server contract mismatch for {key}: {actual.get(key)!r} != {expected[key]!r}')


def observation(state, head, wrist, prompt=PROMPT, *, wrist_left=None, arm_mode='single'):
    _, _, camera_map, action_dim = contract_spec(arm_mode)
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (action_dim,) or not np.isfinite(state).all():
        raise ValueError(f'Pi0.5 {arm_mode} mode requires a finite {action_dim}-D model-frame state')
    images = {}
    image_inputs = [('head_left', head)]
    if arm_mode == 'dual':
        image_inputs.extend((('wrist_left', wrist_left), ('wrist_right', wrist)))
    else:
        image_inputs.append(('wrist_right', wrist))
    for key, image in image_inputs:
        if image is None:
            raise ValueError(f'{key} is required for {arm_mode} Pi0.5 inference')
        image = np.asarray(image)
        if image.shape != (480, 640, 3) or image.dtype != np.uint8:
            raise ValueError(f'{key} must be RGB uint8 HWC 480x640x3')
        images[key] = np.ascontiguousarray(image)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('Pi0.5 requires a nonempty task prompt')
    return {'images': images, 'state': state.copy(), 'prompt': prompt}


def absolute_actions(result, arm_mode='single'):
    _, _, _, action_dim = contract_spec(arm_mode)
    actions = np.asarray(result['actions'], dtype=np.float64)
    # The standard OpenPI policy has already unnormalized, added the observed
    # state back to the first seven dimensions, and truncated padding to 8.
    if actions.shape != (HORIZON, action_dim) or not np.isfinite(actions).all():
        raise ValueError(f'Expected finite absolute OpenPI actions (50, {action_dim}), got {actions.shape}')
    return actions.copy()
