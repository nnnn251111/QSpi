#!/usr/bin/env python3
"""Paired recorded-image inference. No hardware; this is not a closed-loop robot evaluation."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

if __package__:
    from . import serve_r1arm_pi05 as server
    from . import r1arm_pi05_contract as wire
    from .r1arm_run_log import RunLog
else:
    import serve_r1arm_pi05 as server
    import r1arm_pi05_contract as wire
    from r1arm_run_log import RunLog


def main():
    parser = server.build_parser()
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--chunks', type=int, default=12)
    parser.add_argument('--delay', type=int, default=5)
    parser.add_argument('--prefix-horizon', type=int, default=20)
    args = parser.parse_args()
    if not 0 < args.delay < args.prefix_horizon <= 40 or args.chunks < 3:
        raise ValueError('Require 0 < delay < prefix horizon <= 40 and chunks >= 3')
    if args.arm_mode != 'single' or not args.asset_id:
        raise ValueError('Specify --arm-mode single and --asset-id')
    source_meta = json.loads((args.source_run / 'run.json').read_text())
    paths = sorted((args.source_run / 'chunks').glob('chunk_*.npz'))[:args.chunks]
    if len(paths) < args.chunks:
        raise ValueError('Not enough recorded chunks')
    args.output_root.mkdir(parents=True, exist_ok=False)
    args.checkpoint, _, _ = wire.load_contract(args.checkpoint, args.asset_id, 'single')
    policy, _ = server.load_policy(args)
    shared = {**source_meta['args'], 'checkpoint': str(args.checkpoint),
              'asset_id': args.asset_id, 'mode': 'observe', 'offline_counterfactual': True,
              'source_run': str(args.source_run), 'rtc_delay_steps': args.delay,
              'rtc_prefix_horizon': args.prefix_horizon, 'execute_chunk_steps': 10}
    logs = {}
    try:
        for mode in ('async', 'rtc'):
            logs[mode] = RunLog(args.output_root / mode,
                               {'args': {**shared, 'chunk_mode': mode}, 'joint_names': list(wire.ARM_JOINT_NAMES),
                                'note': 'Paired fixed observations and noise; predicted targets only, no motor execution.'})
        previous = None
        start = time.monotonic()
        observed_unix = time.time()
        latencies = {'async': [], 'rtc': []}
        for n, path in enumerate(paths):
            arrays = np.load(path)
            state = arrays['state']
            head = cv2.cvtColor(cv2.imread(str(path.with_name(path.stem + '_head.png'))), cv2.COLOR_BGR2RGB)
            wrist = cv2.cvtColor(cv2.imread(str(path.with_name(path.stem + '_wrist.png'))), cv2.COLOR_BGR2RGB)
            obs = wire.observation(state, head, wrist, shared['task'], arm_mode='single')
            noise = np.random.default_rng(n).standard_normal((50, 32)).astype(np.float32)
            outputs = {}
            for mode in ('async', 'rtc'):
                context = None
                if mode == 'rtc' and previous is not None:
                    prefix = np.tile(state, (50, 1))
                    prefix[:40] = previous[10:]
                    context = dict(prefix=prefix, delay=args.delay, horizon=args.prefix_horizon, max_guidance=10.)
                began = time.monotonic()
                result = policy.infer(obs, noise=noise, rtc=context)
                raw = wire.absolute_actions(result, 'single')
                elapsed = time.monotonic() - began
                latencies[mode].append(elapsed)
                outputs[mode] = raw
                log = logs[mode]
                log.save_chunk(n, state=state, head_rgb=head, wrist_rgb=wrist, raw=raw, clipped=raw,
                               inference_seconds=elapsed, chunk_mode=mode, offline_counterfactual=True,
                               prompt=shared['task'], rtc=context is not None)
                for k, action in enumerate(raw[args.delay:args.delay+10]):
                    log.record('policy', step=n*10+k, chunk_id=n, chunk_step=args.delay+k,
                               monotonic_time=start+(n*10+k)/30, unix_time=observed_unix+(n*10+k)/30,
                               target=action, raw_action=action, robot_state=state,
                               policy_command_enabled=False, select_seconds=elapsed, prompt=shared['task'],
                               rtc={'version': 1, 'mode': 'guided', 'delay': args.delay, 'horizon': args.prefix_horizon}
                                   if mode == 'rtc' and n else None)
            previous = outputs['rtc']
            print(f'paired chunk {n}: baseline={latencies["async"][-1]:.3f}s rtc={latencies["rtc"][-1]:.3f}s', flush=True)
        # A zero-weight RTC graph must reproduce standard inference with identical noise.
        neutral = dict(prefix=np.tile(state, (50, 1)), delay=0, horizon=0, max_guidance=10.)
        plain = policy.infer(obs, noise=noise)['actions']
        zero = policy.infer(obs, noise=noise, rtc=neutral)['actions']
        np.testing.assert_allclose(plain, zero, rtol=2e-5, atol=2e-5)
        # Round-trip verifies absolute -> current-state delta -> quantile norm -> absolute.
        transformed = policy._input_transform({**obs, 'actions': previous.copy()})
        recovered = policy._output_transform({'state': transformed['state'], 'actions': transformed['actions']})['actions']
        np.testing.assert_allclose(previous, recovered, rtol=2e-5, atol=2e-5)
        report = dict(source_run=str(args.source_run), chunks=len(paths),
                      logs={k: str(v.path) for k,v in logs.items()},
                      latency_warm_median={k: float(np.median(v[1:])) for k,v in latencies.items()},
                      zero_guidance_matches_baseline=True, absolute_prefix_roundtrip=True,
                      limitation='Fixed recorded observations; not closed-loop and not actual motor smoothness.')
        (args.output_root / 'comparison.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
    finally:
        for log in logs.values():
            log.close(status='error' if sys.exc_info()[0] else 'completed')


if __name__ == '__main__':
    main()
