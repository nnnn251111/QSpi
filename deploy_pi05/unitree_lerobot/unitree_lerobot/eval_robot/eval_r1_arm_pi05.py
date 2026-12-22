#!/usr/bin/env python3
"""Deploy OpenPI Pi0.5 on R1Arm with the shared 90 Hz joint controller.

Start serve_r1arm_pi05.py in the OpenPI environment first. --mode check uses
synthetic or recorded observations without opening cameras, serial ports or DDS.
--observation-source dataset feeds recorded images/state while execute/observe
still connect real hardware. Dataset playback advances only on policy steps.
Server actions are already absolute model-frame targets; never add state again.
"""
from __future__ import annotations

import argparse
from collections import deque
import contextlib
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

if __package__:
    from .r1arm_pi05_args import add_hardware_arguments
    from .r1arm_pi05_hardware import DualArmHardware
    from .r1arm_pi05_player import AsyncPolicyPlayer
    from . import r1arm_hardware as hw
    from . import r1arm_pi05_contract as wire
    from .r1arm_openpi_client import CLIENT_SRC, OpenPIConnection, QSpiPerceptionError
else:
    from r1arm_pi05_args import add_hardware_arguments
    from r1arm_pi05_hardware import DualArmHardware
    from r1arm_pi05_player import AsyncPolicyPlayer
    import r1arm_hardware as hw
    import r1arm_pi05_contract as wire
    from r1arm_openpi_client import CLIENT_SRC, OpenPIConnection, QSpiPerceptionError

WORKSPACE = Path(__file__).resolve().parents[3]


class R1ArmPi05:
    def __init__(self, args, arm_config, connection=None):
        self.args = args
        self.arm_mode = args.arm_mode
        self.action_dim = 16 if self.arm_mode == 'dual' else 8
        self.checkpoint, self.stats, self.contract = wire.load_contract(args.checkpoint, args.asset_id, self.arm_mode)
        lower = [arm_config.ARM_LIMITS[name][0] for name in wire.ARM_JOINT_NAMES[:7]]
        upper = [arm_config.ARM_LIMITS[name][1] for name in wire.ARM_JOINT_NAMES[:7]]
        one_lower = np.r_[lower, hw.DEX1_SIM_CLOSE]
        one_upper = np.r_[upper, hw.DEX1_SIM_OPEN]
        self.action_lower = np.tile(one_lower, 2 if self.arm_mode == 'dual' else 1)
        self.action_upper = np.tile(one_upper, 2 if self.arm_mode == 'dual' else 1)
        self.connection = connection if connection is not None else OpenPIConnection(args)
        try:
            wire.validate_server_metadata(self.connection.metadata, self.contract)
            qspi = self.connection.metadata.get('qspi_contract')
            if qspi:
                cfg=qspi['config']
                if args.chunk_mode != 'async' or args.execute_chunk_steps != cfg['observation_stride'] or args.frequency != cfg['action_fps']:
                    raise ValueError('QSpi requires async chunks at the trained observation/action cadence')
            if getattr(args, 'chunk_mode', 'legacy') == 'rtc':
                rtc = self.connection.metadata.get('r1arm_rtc', {})
                if rtc.get('version') != 1 or rtc.get('mode') != 'guided':
                    raise RuntimeError('RTC requires serve_r1arm_pi05.py --rtc; old server must be restarted')
        except BaseException:
            self.close()
            raise
        self.chunk_id = -1
        self.queue = deque()
        self.chunk_observed_at = 0.
        self.qspi_reset = bool(self.connection.metadata.get('qspi_contract'))

    def reset(self):
        # Standard OpenPI infer is stateless apart from its random key. Reset
        # only our action queue; do not reuse a pre-pause observation/chunk.
        self.queue.clear()
        self.qspi_reset = bool(self.connection.metadata.get('qspi_contract'))

    def check_state(self, state):
        state = np.asarray(state, dtype=float)
        if state.shape != (self.action_dim,) or not np.isfinite(state).all():
            raise ValueError(f'Expected finite model-frame state ({self.action_dim},)')
        one_margin = np.r_[np.full(7, self.args.state_arm_margin), self.args.state_gripper_margin]
        margin = np.tile(one_margin, self.action_dim // 8)
        if np.any(state < self.action_lower - margin) or np.any(state > self.action_upper + margin):
            raise ValueError(f'Robot state outside physical model limits: {state}')

    def wire_observation(self, frame):
        observation=wire.observation(frame['state'], frame['head'], frame['wrist'], frame['task'],
                                arm_mode=self.arm_mode, wrist_left=frame.get('wrist_left'))
        if getattr(self, 'qspi_record_run', None):
            observation['_qspi_capture'] = dict(run_id=self.qspi_record_run,
                observation_monotonic=frame['observation_monotonic'],
                head_timestamp=frame['head_timestamp'], wrist_timestamp=frame['wrist_timestamp'])
        if self.qspi_reset:
            observation['_qspi_reset']=True
            self.qspi_reset=False
        return observation

    def wire_actions(self, result):
        return wire.absolute_actions(result, self.arm_mode)

    def select(self, frame):
        started = time.monotonic()
        raw_chunk, timing = None, None
        if not self.queue:
            observed_at = frame.get('observation_monotonic', started)
            images = dict(wrist_left=frame.get('wrist_left')) if self.arm_mode == 'dual' else {}
            obs = wire.observation(frame['state'], frame['head'], frame['wrist'], frame['task'],
                                   arm_mode=self.arm_mode, **images)
            result = self.connection.infer(obs)
            if time.monotonic() - observed_at > getattr(self.args, 'max_action_age', 1.):
                raise TimeoutError('Inference response exceeded --max-action-age; no action accepted')
            raw_chunk = wire.absolute_actions(result, self.arm_mode)
            self.chunk_id += 1
            timing = result.get('server_timing', result.get('policy_timing'))
            self.queue.extend((i, raw.copy()) for i, raw in enumerate(raw_chunk[:self.args.execute_chunk_steps]))
            self.chunk_observed_at = observed_at
        if time.monotonic() - self.chunk_observed_at > getattr(self.args, 'max_action_age', 1.):
            self.reset()
            raise TimeoutError('Queued action expired; no old action will be replayed')
        index, raw = self.queue.popleft()
        # Normalizer actions statistics describe DELTAS during training. They
        # must never be used as limits for the absolute actions returned here.
        target = np.clip(raw, self.action_lower, self.action_upper)
        return dict(raw=raw, target=target, raw_chunk=raw_chunk, chunk_id=self.chunk_id, chunk_step=index,
                    select_seconds=time.monotonic() - started, inference_started=started, server_timing=timing)

    def close(self):
        self.connection.close()


class EvalKeyboard(hw.DeployKeyboard):
    def _handle_char(self, ch):
        if ch in ('x', 'X'):
            self._push('home')
        elif ch in ('s', 'S'):
            self._push('continuous')
        else:
            super()._handle_char(ch)


def dual_arm_profiles(args):
    reference = hw._load_file_module('_pi05_reference_dual_config', args.teleop_root / 'dual/config.py')
    sdk_root = args.sdk_root.expanduser().resolve()
    options, layouts = {}, {}
    for side in ('right', 'left'):
        profile = argparse.Namespace(**vars(args))
        profile.arm_side = side
        profile.home_recovery = not args.skip_home
        profile.left_j7_turn_offset = 2 * np.pi * args.left_j7_turns if side == 'left' else 0.
        profile.port = getattr(args, side + '_port') or str(reference.PORTS[side])
        reference_calib = reference.CALIBRATIONS[side]
        if sdk_root != reference.SDK_ROOT:
            reference_calib = sdk_root / 'config' / reference_calib.name
        profile.calib = getattr(args, side + '_calib') or reference_calib
        reference.parse_home(','.join(map(str, args.right_home_q if side == 'right' else args.left_home_q)), side)
        profile.dex1_side = side
        standard_bridge = profile.teleop_root / 'build/r1arm_sdk_bridge/libr1arm_sdk_bridge.so'
        verified_bridge = profile.teleop_root / 'build/dual_sdk_bridge/libr1arm_sdk_bridge.so'
        profile.bridge_lib = Path(profile.bridge_lib or os.environ.get('R1ARM_BRIDGE_LIB') or
                                  (verified_bridge if verified_bridge.is_file() else standard_bridge))
        options[side] = profile
        layouts[side] = hw.SdkLayout.from_args(profile)
    ports = [Path(options[side].port).expanduser().resolve() for side in ('right', 'left')]
    calibs = [layouts[side].calibration.resolve() for side in ('right', 'left')]
    if ports[0] == ports[1]:
        raise ValueError('Dual PI0.5 requires different left and right arm serial ports')
    for side in ('right', 'left'):
        layout, profile = layouts[side], options[side]
        layout.validate()
        path = Path(profile.port).expanduser().resolve()
        if not path.exists() or not os.access(path, os.R_OK | os.W_OK):
            raise RuntimeError(f'{side} arm serial port missing or inaccessible: {profile.port}')
        expected_interface = 'if01' if side == 'right' else 'if03'
        if any(serial in profile.port for serial in ('FTANPO49-if', 'FTBPG771-if')) and expected_interface not in profile.port:
            raise ValueError(f'{side} arm should use {expected_interface}, got {profile.port}')
    if calibs[0] == calibs[1] or calibs[0].samefile(calibs[1]):
        raise ValueError('Dual PI0.5 requires separate left and right calibration files')
    return options, layouts



def confirm_dual_hardware(args, layouts, options):
    word = 'MOVE' if args.mode == 'execute' else 'HOLD'
    print('\nREAL DUAL R1ARM HARDWARE WILL BE ENABLED')
    for side in ('right', 'left'):
        print(f'  {side}: serial={options[side].port}; calibration={layouts[side].calibration}')
    print('  Left mapping: unchanged reference dual v5; no extra J7 turn correction')
    print(f'  DDS: domain={args.dds_domain}, interface={args.dds_interface}; policy/motor rate={args.frequency:g}/{args.arm_rate:g} Hz')
    print('  Home: each arm moves to its configured ARM_INIT unless --skip-home is set.')
    if args.observation_source == 'dataset':
        print('  Observations: recorded images + live joint state; recorded actions are NOT replayed.')
        print('  WARNING: recorded images cannot show current objects, collisions or grasp failures.')
    print('Keep the emergency stop reachable and support both arms during startup/shutdown.')
    if not args.no_confirm and input(f'Type {word} to continue: ').strip() != word:
        raise SystemExit('Cancelled; hardware was not opened')


def record_selection(recorder, policy, frame, selected, args):
    if recorder is None:
        return
    if selected['raw_chunk'] is not None:
        raw = selected['raw_chunk']
        recorder.save_chunk(
            selected['chunk_id'], state=frame['state'], head_rgb=frame['head'], wrist_rgb=frame['wrist'],
            raw=raw, clipped=np.clip(raw, policy.action_lower, policy.action_upper),
            images={'head_left': frame['head'], 'wrist_left': frame['wrist_left'], 'wrist_right': frame['wrist']} if policy.arm_mode == 'dual' else None,
            execute_steps=args.execute_chunk_steps, observation_source=frame['source'], deployment_mode=args.mode,
            action_space='absolute_model', prompt=frame['task'], server_timing=selected['server_timing'],
            chunk_mode=args.chunk_mode, rtc=selected.get('rtc'),
            inference_seconds=selected['select_seconds'], head_timestamp=frame.get('head_timestamp'),
            wrist_timestamp=frame.get('wrist_timestamp'),
            frame_index=frame.get('frame_index'), episode_index=frame.get('episode_index'),
            dataset_offset=frame.get('dataset_offset'), state_source=frame.get('state_source'),
        )


def deploy(args, policy, recorder, source=None):
    if getattr(args, 'qspi_record', False) and (recorder is None or source is not None or
            args.arm_mode != 'single' or not policy.connection.metadata.get('qspi_contract')):
        raise ValueError('--qspi-record requires a logged, live, single-arm QSpi run')
    if args.observation_source == 'dataset' and source is None:
        raise ValueError('Dataset deployment requires recorded observations')
    if args.arm_mode == 'dual' and source is not None:
        if args.dataset_state_source != 'live':
            raise ValueError('Dual-arm dataset hardware requires --dataset-state-source live')
        if not 0 <= args.start_frame < len(source):
            raise ValueError('--start-frame is beyond the selected dataset episode')
        first = source.frame(args.start_frame)
        wire.observation(first['state'], first['head'], first['wrist'], args.task or first['task'],
                         arm_mode='dual', wrist_left=first.get('wrist_left'))
    if not args.auto_start and not sys.stdin.isatty():
        raise ValueError('Interactive deployment needs a terminal; --auto-start enables unattended execution')
    dual = args.arm_mode == 'dual'
    if dual:
        options, layouts = dual_arm_profiles(args)
        layout = layouts['right']
    else:
        options, layouts = None, None
        layout = hw.SdkLayout.from_args(args)
        layout.validate()
    modules = hw.load_r1arm_modules(layout, require_dex1=True)
    if dual:
        validate_port = getattr(modules.sdk, 'validate_arm_port', None)
        if validate_port is None:
            validate_port = hw._load_file_module('_pi05_dual_config',
                                                layout.teleop_root / 'dual/config.py').validate_arm_port
        for side in ('right', 'left'):
            validate_port(options[side].port)
            modules.sdk.validate_calibration_file(layouts[side].calibration)
    print(f'[Pi0.5] checkpoint={policy.checkpoint}; horizon=50; execute_steps={args.execute_chunk_steps}', flush=True)
    policy_path = 'policy target + trajectory shaper' if args.shape_policy_actions else 'direct final position target'
    print(f'[control] reference teleop output, {policy_path}; policy={args.frequency:g} Hz motor={args.arm_rate:g} Hz; '
          f'kp/kd={args.kp:g}/{args.kd:g}; dq_target=0; gravity_ff={args.gravity_ff}', flush=True)
    if recorder is not None:
        recorder.record('events', event='hardware_config', calibration_path=layout.calibration,
                        calibration_text=layout.calibration.read_text(), port=args.port,
                        dds_interface=args.dds_interface, dex1_side=args.dex1_side,
                        arm_profiles=({side: dict(port=options[side].port,
                                                  calibration_path=layouts[side].calibration,
                                                  calibration_text=layouts[side].calibration.read_text())
                                       for side in ('right', 'left')} if dual else None))
    cameras, robot, preview, player = [], None, None, None
    video_recorder = None
    keyboard, handlers = EvalKeyboard(), {}
    running = True
    def stop(signum, _frame):
        nonlocal running
        running = False
    try:
        if args.observation_source == 'live':
            camera_inputs = [('head', args.head_camera)]
            if dual:
                camera_inputs.extend((('left_wrist', args.left_wrist_camera), ('right_wrist', args.right_wrist_camera)))
            else:
                camera_inputs.append(('wrist', args.wrist_camera))
            for name, device in camera_inputs:
                camera_kwargs = hw._camera_kwargs(args, name)
                camera_kwargs['fourcc'] = getattr(args, name + '_fourcc', None) or args.camera_fourcc
                if name == 'head' and args.head_camera_spec:
                    camera = hw.LatestTeleopCamera(args.teleop_root, args.head_camera_spec, **camera_kwargs)
                else:
                    camera = hw.LatestOpenCVCamera(name, str(camera_path(device)), **camera_kwargs)
                cameras.append(camera)
                camera.wait(args.camera_wait)
            if dual:
                print(f'  head_left camera: {args.head_camera_spec or args.head_camera}\n  wrist_left camera: {args.left_wrist_camera}\n  wrist_right camera: {args.right_wrist_camera}', flush=True)
            elif not args.head_camera_spec:
                hw.warn_camera_roles(args.head_camera, args.wrist_camera, allow_swapped=args.allow_swapped_cameras)
        if getattr(args, 'qspi_record', False):
            sys.path.insert(0, str(WORKSPACE.parent/'src'))
            from qspi.recording import CameraRecorder
            def camera_pair():
                head, head_time = cameras[0].latest_with_timestamp(args.max_image_age)
                wrist, wrist_time = cameras[1].latest_with_timestamp(args.max_image_age)
                return head, head_time, wrist, wrist_time
            policy.qspi_record_run = recorder.path.name
            video_recorder = CameraRecorder(recorder.path/'qspi', camera_pair, fps=30)
            video_recorder.start()
            recorder.record('events', event='qspi_recording', run_id=policy.qspi_record_run,
                            camera_folder=str(recorder.path/'qspi'))
        if dual:
            confirm_dual_hardware(args, layouts, options)
            robot = DualArmHardware(modules, layouts, options, execute=args.mode == 'execute', run_log=recorder)
        else:
            hw.confirm_hardware(args, layout)
            robot = hw.R1ArmHardware(modules, layout, args, execute=args.mode == 'execute', run_log=recorder)
        robot.start()
        hold_pose = robot.observation().copy()
        keyboard.start()
        if args.show:
            preview = hw.CameraPreview(keyboard, jpeg_path=args.preview_path, enable_gui=args.show_gui,
                                       http_host=args.preview_host, http_port=args.preview_port,
                                       image_labels=('head_left', 'wrist_left', 'wrist_right') if dual else ('head_left', 'wrist_right'))
            preview.start()
        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.signal(signum, stop)
        policy.reset()
        if source is None and (dual or getattr(args, 'chunk_mode', 'legacy') in ('async', 'rtc')):
            player = AsyncPolicyPlayer(policy)
        control, remaining, step = ('continuous' if args.auto_start else 'hold'), 0, 0
        if video_recorder is not None:
            recorder.record('events', event='qspi_control', control=control)
        dataset_index, cached_index, cached_frame = args.start_frame, None, None
        limit = min(len(source) - args.start_frame, args.max_frames or len(source)) if source is not None else args.max_frames
        if source is not None:
            print(f'[dataset hardware test] source={source.path}; start={dataset_index}; '
                  f'state_source={args.dataset_state_source}; steps={limit}; GT is logging-only', flush=True)
        started = time.monotonic()
        print('[keys] s/p: continuous; Space: one action block; h: hold; x: reference home; q/Esc/Ctrl+C: exit', flush=True)
        while running and (not args.duration or time.monotonic() - started < args.duration):
            tick = time.monotonic()
            command = keyboard.poll()
            if command == 'quit':
                break
            state = robot.observation()
            if command == 'home' and dual:
                control, remaining = 'hold', 0
                policy.reset()
                if player is not None:
                    player.reset()
                robot.reset_home()
            elif command == 'hold':
                control, remaining = 'hold', 0
                if dual:
                    robot.hold()
                policy.reset()
                if player is not None:
                    player.reset()
            elif command == 'continuous' and control != 'continuous':
                control = 'continuous'
                policy.reset()
                if player is not None:
                    player.reset()
            elif command == 'chunk' and control == 'hold':
                control, remaining = 'block', args.execute_chunk_steps
                policy.reset()
                if player is not None:
                    player.reset()
            if video_recorder is not None and command is not None:
                recorder.record('events', event='qspi_control', control=control, command=command)
            if source is not None:
                if dataset_index >= len(source) or (limit and step >= limit):
                    break
                if cached_index != dataset_index:
                    cached_frame = source.frame(dataset_index)
                    cached_index = dataset_index
                recorded_state = cached_frame['state']
                frame = dict(cached_frame, recorded_state=recorded_state,
                             state=recorded_state if args.dataset_state_source == 'dataset' else state,
                             state_source=args.dataset_state_source, source='dataset', dataset_offset=dataset_index)
                head, wrist = frame['head'], frame['wrist']
                wrist_left = frame.get('wrist_left')
                head_time, wrist_time, skew = None, None, None
            else:
                head, head_time = cameras[0].latest_with_timestamp(args.max_image_age)
                if dual:
                    wrist_left, left_time = cameras[1].latest_with_timestamp(args.max_image_age)
                    wrist, wrist_time = cameras[2].latest_with_timestamp(args.max_image_age)
                    skew = max(head_time, left_time, wrist_time) - min(head_time, left_time, wrist_time)
                else:
                    wrist_left, left_time = None, None
                    wrist, wrist_time = cameras[1].latest_with_timestamp(args.max_image_age)
                    skew = abs(head_time - wrist_time)
                if args.max_camera_skew and skew > args.max_camera_skew:
                    raise RuntimeError(f'Camera skew {skew:.3f}s exceeds {args.max_camera_skew:.3f}s')
                frame = dict(state=state, head=head, wrist=wrist, task=args.task, source='live', state_source='live',
                             head_timestamp=head_time, wrist_timestamp=wrist_time, camera_skew_seconds=skew)
                if dual:
                    frame.update(wrist_left=wrist_left, wrist_left_timestamp=left_time)
            if args.task:
                frame['task'] = args.task
            frame['observation_monotonic'] = min(
                [tick] + ([head_time, wrist_time] + ([left_time] if dual else [])
                          if head_time is not None else []))
            if preview is not None:
                if dual:
                    preview.update_images({'head_left': head, 'wrist_left': wrist_left, 'wrist_right': wrist})
                else:
                    preview.update(head, wrist)
                if args.show_gui:
                    preview.pump_gui()
            policy.check_state(state)
            if control == 'hold':
                if not dual:
                    robot.set_policy_target(hold_pose)
            else:
                policy.check_state(frame['state'])
                selected = player.select(frame) if player is not None else policy.select(frame)
                if selected is None:
                    time.sleep(max(0., 1 / args.frequency - (time.monotonic() - tick)))
                    continue
                record_selection(recorder, policy, selected.get('source_frame', frame), selected, args)
                # Do not send a result after SIGINT/SIGTERM during network inference.
                if not running:
                    break
                robot.set_policy_target(selected['target'], chunk_id=selected['chunk_id'], chunk_step=selected['chunk_step'])
                if args.mode == 'execute':
                    hold_pose = selected['target'].copy()
                if recorder is not None:
                    recorder.record('policy', step=step, observation_source=frame['source'],
                                    state=frame['state'], robot_state=state,
                                    recorded_state=frame.get('recorded_state'), state_source=frame['state_source'],
                                    gt=frame.get('action'), frame_index=frame.get('frame_index'),
                                    episode_index=frame.get('episode_index'), dataset_offset=frame.get('dataset_offset'),
                                    raw_action=selected['raw'], target=selected['target'],
                                    chunk_id=selected['chunk_id'], chunk_step=selected['chunk_step'],
                                    policy_command_enabled=args.mode == 'execute', select_seconds=selected['select_seconds'],
                                    observation_monotonic=selected['inference_started'],
                                    execute_steps=args.execute_chunk_steps, control_mode=control,
                                    chunk_mode=args.chunk_mode, rtc=selected.get('rtc'),
                                    clipped=not np.array_equal(selected['raw'], selected['target']),
                                    camera_skew_seconds=skew, head_timestamp=head_time, wrist_timestamp=wrist_time,
                                    wrist_left_timestamp=frame.get('wrist_left_timestamp'),
                                    track_error=(selected['target'][np.r_[0:7, 8:15]] - state[np.r_[0:7, 8:15]]
                                                 if dual else selected['target'][:7] - state[:7]), prompt=frame['task'],
                                    gripper_command_model=robot._last_gripper_target)
                if step % args.log_every == 0:
                    print(f"[Pi0.5] step={step} chunk={selected['chunk_id']}:{selected['chunk_step']} "
                          f"select={selected['select_seconds']:.3f}s target={np.round(selected['target'], 4)}", flush=True)
                step += 1
                if source is not None:
                    dataset_index += 1
                if control == 'block':
                    remaining -= 1
                    if remaining == 0:
                        control = 'hold'
                        if dual:
                            robot.hold()
                        if player is not None:
                            player.reset()
                if limit and step >= limit:
                    break
            time.sleep(max(0., 1 / args.frequency - (time.monotonic() - tick)))
    finally:
        if video_recorder is not None:
            recorder.record('events', event='qspi_control', control='stopping')
        try:
            if robot is not None:
                robot.close()
        finally:
            if player is not None:
                player.close()
            if video_recorder is not None:
                try:
                    video_recorder.close()
                    import json
                    import urllib.request
                    url = policy.connection.metadata.get('qspi_frontend', 'http://127.0.0.1:8780')
                    request = urllib.request.Request(url+'/finish',
                        data=json.dumps({'run_id': policy.qspi_record_run}).encode(), method='POST')
                    with urllib.request.urlopen(request, timeout=10):
                        pass
                except Exception as exc:
                    print(f'[QSpi recording] Frontend flush failed: {exc}; raw recording retained', flush=True)
            for signum, previous in handlers.items():
                signal.signal(signum, previous)
            try:
                keyboard.close()
                if preview is not None:
                    preview.close()
            finally:
                for camera in cameras:
                    camera.close()
                if recorder is not None:
                    recorder.record('events', event='hardware_closed')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=WORKSPACE / 'checkpoints/openpi/pi05_r1arm_dual_lora/red_apple_black_plate_b16_20261127_070022/49999')
    parser.add_argument('--arm-mode', choices=('single', 'dual'), default='dual',
                        help='Use 8-D one-arm or 16-D dual-arm weights; dual action order is right then left.')
    parser.add_argument('--asset-id')
    parser.add_argument('--policy-host', default='127.0.0.1')
    parser.add_argument('--policy-port', type=int, default=8000)
    parser.add_argument('--openpi-client-src', type=Path, default=CLIENT_SRC)
    parser.add_argument('--connect-timeout', type=float, default=10.)
    parser.add_argument('--request-timeout', type=float, default=1.)
    parser.add_argument('--head-camera-spec', help='Use teleop camera spec, e.g. backend=realsense with a fixed serial.')
    parser.add_argument('--task', '--prompt', default='pick up the small red apple and place it on the black plate')
    parser.add_argument('--mode', choices=('check', 'observe', 'execute'), default='check')
    parser.add_argument('--qspi-record', action='store_true', help='Record live cameras independently; render QSpi video after deployment')
    parser.add_argument('--observation-source', choices=('live', 'dataset'), default='live')
    parser.add_argument('--dataset-root', '--input', dest='dataset_root', type=Path,
                        help='LeRobot root, MCAP file or MCAP directory used as recorded observations')
    parser.add_argument('--dataset-state-source', choices=('dataset', 'live'), default='dataset',
                        help='With recorded images, use recorded state (default) or measured robot state')
    parser.add_argument('--repo-id', default='local/red_apple_black_plate_dual_20261127')
    parser.add_argument('--episode', type=int, default=0)
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--video-backend', choices=('pyav', 'torchcodec'), default='pyav')
    parser.add_argument('--execute-chunk-steps', '--n-action-steps', type=int, default=10,
                        help='Live dual: replan interval in 30 Hz ticks; Space executes this many actions. '
                             'Recorded/single mode: number of prefix actions used per request.')
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--chunk-mode', choices=('legacy', 'async', 'rtc'), default='legacy',
                        help='legacy: unchanged path; async: time-aligned chunks; rtc: async + denoising guidance')
    parser.add_argument('--rtc-delay-steps', type=int, default=5, help='Measured observation-to-response budget in 30 Hz ticks')
    parser.add_argument('--rtc-prefix-horizon', type=int, default=20, help='Old-plan prefix attention end (exclusive)')
    parser.add_argument('--rtc-max-guidance', type=float, default=10.)
    parser.add_argument('--duration', type=float, default=0.)
    add_hardware_arguments(parser)
    parser.set_defaults(head_camera=None, left_wrist_fourcc='MJPG', right_wrist_fourcc='MJPG')
    return parser


def validate_args(args):
    arm_mode = getattr(args, 'arm_mode', 'single')
    args.asset_id = args.asset_id or os.environ.get(
        'R1ARM_LEROBOT_REPO', 'local/red_apple_black_plate_dual_20261127' if arm_mode == 'dual' else 'local/tube_classification')
    if not 1 <= args.execute_chunk_steps <= wire.HORIZON:
        raise ValueError('--execute-chunk-steps must be between 1 and 50')
    if args.chunk_mode == 'rtc':
        if args.observation_source != 'live':
            raise ValueError('RTC deployment currently requires live observations')
        if not 1 <= args.rtc_delay_steps < args.rtc_prefix_horizon <= 50 - args.execute_chunk_steps:
            raise ValueError('Require 1 <= RTC delay < prefix horizon <= 50 - replan interval')
        if not np.isfinite(args.rtc_max_guidance) or not 0 < args.rtc_max_guidance <= 100:
            raise ValueError('RTC max guidance must be in (0,100]')
    if not 0 < args.policy_port < 65536 or not args.task.strip():
        raise ValueError('Policy port and task prompt must be valid')
    nonnegative = {'max_frames', 'duration', 'max_camera_skew', 'state_arm_margin', 'state_gripper_margin',
                   'episode', 'start_frame'}
    positive = {'connect_timeout', 'request_timeout', 'max_action_age', 'log_every', 'frequency', 'arm_rate', 'kp', 'kd',
                'max_joint_speed', 'max_command_lead', 'max_gripper_speed', 'trajectory_position_gain',
                'trajectory_velocity_gain', 'trajectory_max_acceleration', 'trajectory_max_jerk', 'tau_clip',
                'action_timeout', 'feedback_timeout', 'foc_timeout', 'home_joint_speed', 'home_timeout',
                'home_tolerance', 'home_velocity_tolerance', 'camera_fps', 'camera_wait', 'max_image_age'}
    for key in positive | nonnegative:
        value = getattr(args, key)
        if not np.isfinite(value) or value < 0 or (key in positive and value == 0):
            raise ValueError(f'Invalid --{key.replace("_", "-")}')
    if args.reset_blend_frames < 1 or not 0 < args.home_recovery_margin <= .25:
        raise ValueError('Require reset-blend-frames>=1 and home-recovery-margin in (0,0.25]')
    if arm_mode == 'dual' and (args.home_joint_speed != args.max_joint_speed
                              or args.home_tolerance != .05 or args.home_velocity_tolerance != .05):
        raise ValueError('Reference dual home uses normal max-joint-speed and fixed measured tolerances 0.05')
    if arm_mode == 'dual' and (not np.isclose(args.frequency, 30.) or not np.isclose(args.arm_rate, 90.)):
        raise ValueError('This reference/data contract requires policy=30 Hz and motor=90 Hz')
    if arm_mode == 'dual' and (args.left_j3_convention != 'mirrored' or args.left_j2_convention != 'mirrored'
                               or args.left_j4_convention != 'model' or args.left_j6_convention != 'mirrored'
                               or args.left_j7_turns != 0):
        raise ValueError('Dual policy must use the unchanged reference v5 joint mapping')
    if args.arm_rate < args.frequency or (args.camera_width, args.camera_height) != (640, 480):
        raise ValueError('Require motor rate >= policy rate and camera resolution 640x480')
    if args.no_save_log and (args.rerun or args.rerun_save):
        raise ValueError('Rerun requires logging')
    if args.observation_source == 'dataset':
        if arm_mode == 'dual' and args.mode != 'check' and args.dataset_state_source != 'live':
            raise ValueError('Dual-arm dataset hardware requires --dataset-state-source live')
        if args.dataset_root is None or not args.dataset_root.expanduser().exists():
            raise ValueError('--observation-source dataset requires an existing --dataset-root')
        if args.mode == 'check' and args.dataset_state_source == 'live':
            raise ValueError('Measured dataset state requires execute/observe mode; check does not open hardware')
    if args.mode != 'check' and args.observation_source == 'live':
        if args.head_camera is None and not args.head_camera_spec:
            camera_config = hw._load_file_module('_pi05_camera_defaults',
                                                 args.teleop_root / 'teleop/local_camera_client.py')
            args.head_camera_spec = camera_config.DEFAULT_CAMERAS[0]
        names = ('head', 'left_wrist', 'right_wrist') if arm_mode == 'dual' else ('head', 'wrist')
        for name in names:
            if name == 'head' and args.head_camera_spec:
                continue
            device = getattr(args, name + '_camera')
            path = camera_path(device)
            if not path.exists() or not os.access(path, os.R_OK | os.W_OK):
                raise RuntimeError(f'{name} camera missing or inaccessible: {path}')


def camera_path(device):
    if device.isdecimal():
        return Path('/dev/video' + device)
    direct = Path(device).expanduser()
    if direct.is_absolute() or direct.exists():
        return direct
    matches = sorted(Path('/dev/v4l/by-id').glob(f'*{device}*-video-index0'))
    if len(matches) != 1:
        raise ValueError(f'Camera identifier {device!r} must match one /dev/v4l/by-id device; found {matches}')
    return matches[0]


def run(args, recorder=None):
    validate_args(args)
    source = None
    if args.observation_source == 'dataset':
        if __package__:
            from .eval_r1_arm_pi05_dataset import open_episode
        else:
            from eval_r1_arm_pi05_dataset import open_episode
        source = open_episode(args)
        if args.start_frame >= len(source):
            raise ValueError('--start-frame is beyond the selected dataset episode')
        if not np.isclose(args.frequency, source.fps):
            print(f'[timing] dataset={source.fps:g} FPS, playback={args.frequency:g} Hz; one frame advances per action step', flush=True)
    # Loading the pure joint configuration does not open the SDK bus or DDS.
    config_path = args.teleop_root.expanduser().resolve() / 'robot/r1arm_config.py'
    arm_config = hw._load_file_module('_pi05_arm_config', config_path)
    policy = R1ArmPi05(args, arm_config)
    try:
        print(f'[Pi0.5] verified server contract; checkpoint={policy.checkpoint}', flush=True)
        if recorder is not None:
            recorder.record('events', event='deployment_contract', r1arm_contract=policy.contract,
                            server_metadata=policy.connection.metadata, prompt=args.task,
                            observation_source=args.observation_source,
                            dataset_path=str(source.path) if source is not None else None,
                            dataset_state_source=args.dataset_state_source if source is not None else None)
        if args.mode == 'check':
            count = min(args.max_frames or args.execute_chunk_steps, len(source) - args.start_frame) if source is not None else 1
            for offset in range(count):
                if source is not None:
                    index = args.start_frame + offset
                    frame = dict(source.frame(index), source='dataset', state_source='dataset', dataset_offset=index)
                    if args.task:
                        frame['task'] = args.task
                else:
                    image = np.zeros((480, 640, 3), dtype=np.uint8)
                    frame = dict(state=np.asarray(policy.stats['state']['mean']), head=image, wrist=image,
                                 task=args.task, source='synthetic')
                    if args.arm_mode == 'dual':
                        frame['wrist_left'] = image
                selected = policy.select(frame)
                record_selection(recorder, policy, frame, selected, args)
            print(f'CHECK COMPLETE: source={args.observation_source}; frames={count}; '
                  'no robot/camera/serial/DDS opened', flush=True)
        else:
            deploy(args, policy, recorder, source=source)
    finally:
        policy.close()


def main():
    args = build_parser().parse_args()
    recorder = contextlib.nullcontext(None) if args.no_save_log else hw.RunLog(
        args.log_dir, metadata={'args': vars(args), 'runner': 'OpenPI Pi0.5 R1Arm',
                                'joint_names': wire.DUAL_JOINT_NAMES if args.arm_mode == 'dual' else wire.JOINT_NAMES},
        rerun=args.rerun or args.rerun_save, rerun_spawn=args.rerun,
    )
    try:
        with recorder as log:
            run(args, log)
    except QSpiPerceptionError as exc:
        print(f'[QSpi stopped] {exc}; no further actions; inspect recordings before restarting.', flush=True)
        raise SystemExit(2) from None
    finally:
        if not args.no_save_log and args.mode in ('execute', 'observe'):
            try:
                if __package__:
                    from .r1arm_rtc_report import save_report
                else:
                    from r1arm_rtc_report import save_report
                save_report(recorder.path)
            except Exception as exc:
                print(f'[{"QSpi" if args.qspi_record else "RTC"} metrics] report failed: {exc}; raw logs retained', flush=True)
            if args.qspi_record and (recorder.path/'qspi/camera_frames.jsonl').exists():
                try:
                    from qspi.render_deployment import render
                    render(recorder.path, WORKSPACE.parent/'outputs/live_mainline/recordings'/recorder.path.name,
                           recorder.path/'qspi_deployment.mp4')
                except Exception as exc:
                    print(f'[QSpi video] render failed: {exc}; raw recordings retained', flush=True)


if __name__ == '__main__':
    main()
