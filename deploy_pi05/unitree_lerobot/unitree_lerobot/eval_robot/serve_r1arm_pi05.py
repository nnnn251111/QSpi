#!/usr/bin/env python3
"""Serve the R1Arm Pi0.5 Orbax checkpoint in an OpenPI/JAX environment."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys
import shutil

import numpy as np

if __package__:
    from . import r1arm_pi05_contract as wire
    from .r1arm_openpi_config import get_train_config
else:
    import r1arm_pi05_contract as wire
    from r1arm_openpi_config import get_train_config

_WORKSPACE = Path(__file__).resolve().parents[3]
_LOCAL_OPENPI_ROOT = _WORKSPACE / 'openpi-RLT'
DEFAULT_ROOT = Path(os.environ.get('OPENPI_ROOT', str(_LOCAL_OPENPI_ROOT)))
DEFAULT_CHECKPOINT = _WORKSPACE / 'checkpoints/example'


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--openpi-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--arm-mode', choices=('single', 'dual'), default='dual')
    parser.add_argument('--config', help='Defaults to the config matching --arm-mode.')
    parser.add_argument('--asset-id', help='Defaults to the checkpoint asset id for --arm-mode.')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--gpu', help='CUDA_VISIBLE_DEVICES set before importing JAX, e.g. 0')
    parser.add_argument('--num-inference-steps', type=int, default=10)
    parser.add_argument('--prompt', default=wire.PROMPT)
    parser.add_argument('--require-original-config', action='store_true',
                        help='Require pi05_r1arm_lora in the original OpenPI training checkout; disable the bundled inference adapter.')
    parser.add_argument('--warmup', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--inspect', action='store_true', help='Inspect checkpoint/statistics without JAX or model loading.')
    parser.add_argument('--export-client-bundle', type=Path,
                        help='Export only the three contract/statistics files for a remote robot client, then exit.')
    parser.add_argument('--check', action='store_true', help='Load weights and run synthetic inference, then exit; no robot/cameras opened.')
    parser.add_argument('--rtc', action='store_true', help='Enable guided RTC and warm its JAX graph before serving.')
    return parser


def load_policy(args):
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    os.environ['R1ARM_LEROBOT_REPO'] = args.asset_id
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    root = args.openpi_root.expanduser().resolve()
    for path in (root / 'src', root / 'packages/openpi-client/src'):
        if path.is_dir():
            sys.path.insert(0, str(path))
    from openpi.policies import policy_config
    from openpi.training import config
    config_name = args.config or wire.contract_spec(args.arm_mode)[0]
    try:
        cfg = config.get_config(config_name)
        source = f'registered training config from {root}'
    except ValueError:
        if args.require_original_config or config_name != wire.contract_spec(args.arm_mode)[0]:
            raise ValueError(f'{config_name} is not registered in {root}; supply the original training checkout with --openpi-root')
        cfg = get_train_config(args.arm_mode, args.asset_id)
        source = 'bundled inference adapter matching the supplied R1Arm training specification'
    expected = dict(pi05=True, action_dim=32, action_horizon=50, discrete_state_input=True,
                    paligemma_variant='gemma_2b_lora', action_expert_variant='gemma_300m_lora')
    for key, value in expected.items():
        if getattr(cfg.model, key, None) != value:
            raise ValueError(f'Training model config mismatch: {key} must be {value!r}')
    print(f'[Pi0.5] config source: {source}', flush=True)
    print(f'[Pi0.5] checkpoint: {args.checkpoint}; asset_id={args.asset_id}', flush=True)
    policy = policy_config.create_trained_policy(
        cfg, args.checkpoint, default_prompt=args.prompt,
        sample_kwargs={'num_steps': args.num_inference_steps},
    )
    return policy, source


def main():
    args = build_parser().parse_args()
    if not 0 < args.port < 65536 or args.num_inference_steps <= 0 or not args.prompt.strip():
        raise ValueError('Port, inference steps and prompt must be valid')
    default_asset = 'local/red_apple_black_plate_dual_20261127' if args.arm_mode == 'dual' else 'local/tube_classification'
    args.asset_id = args.asset_id or os.environ.get('R1ARM_LEROBOT_REPO', default_asset)
    args.checkpoint, stats, contract = wire.load_contract(args.checkpoint, args.asset_id, args.arm_mode)
    if args.export_client_bundle is not None:
        destination = args.export_client_bundle.expanduser().resolve() / args.checkpoint.name
        destination.mkdir(parents=True, exist_ok=False)
        for relative in (Path('params/_METADATA'), Path('params/manifest.ocdbt'),
                         Path('assets') / args.asset_id / 'norm_stats.json'):
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.checkpoint / relative, target)
        print(f'Client contract bundle (no model weights): {destination}', flush=True)
        return
    args.config = args.config or contract['train_config']
    if args.config != contract['train_config']:
        raise ValueError(f"This R1Arm {args.arm_mode} contract requires --config {contract['train_config']}")
    if args.inspect:
        print(json.dumps(dict(checkpoint=str(args.checkpoint), r1arm_contract=contract), indent=2))
        return
    logging.basicConfig(level=logging.INFO)
    policy, source = load_policy(args)
    if args.rtc:
        if __package__:
            from .r1arm_rtc import RTCPolicy
        else:
            from r1arm_rtc import RTCPolicy
        policy = RTCPolicy(policy, 16 if args.arm_mode == 'dual' else 8)
    if args.warmup or args.check:
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        state = np.asarray(stats['state']['mean'], dtype=np.float32)
        images = dict(wrist_left=image) if args.arm_mode == 'dual' else {}
        result = policy.infer(wire.observation(state, image, image, args.prompt,
                                               arm_mode=args.arm_mode, **images))
        actions = wire.absolute_actions(result, args.arm_mode)
        print(f'[Pi0.5] synthetic inference OK: absolute actions {actions.shape}; no hardware opened', flush=True)
        if args.rtc:
            obs = wire.observation(state, image, image, args.prompt, arm_mode=args.arm_mode, **images)
            obs['_r1arm_rtc'] = dict(prefix=np.tile(state, (50, 1)), delay=10,
                                    horizon=20, max_guidance=10.)
            for _ in range(2):
                result = policy.infer(obs)
                wire.absolute_actions(result, args.arm_mode)
            print(f"[RTC] guided warmup OK: {result['r1arm_rtc']}", flush=True)
    if args.check:
        return
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    metadata = dict(policy.metadata)
    metadata.update(r1arm_contract=contract, config_source=source, checkpoint=str(args.checkpoint))
    print(f'[Pi0.5] serving ws://{args.host}:{args.port}', flush=True)
    WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=metadata).serve_forever()


if __name__ == '__main__':
    main()
