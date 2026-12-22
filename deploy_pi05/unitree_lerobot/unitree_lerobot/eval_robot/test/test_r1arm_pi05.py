from __future__ import annotations

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from unitree_lerobot.eval_robot import eval_r1_arm_pi05 as runner
from unitree_lerobot.eval_robot import r1arm_pi05_contract as wire
from unitree_lerobot.eval_robot.r1arm_openpi_config import R1ArmInputs, R1ArmOutputs


@pytest.fixture
def setup(tmp_path):
    root = tmp_path / 'weights'
    checkpoint = root / '29999'
    (checkpoint / 'params').mkdir(parents=True)
    (checkpoint / 'params/_METADATA').write_text('{}')
    (checkpoint / 'params/manifest.ocdbt').write_bytes(b'checkpoint-manifest')
    path = checkpoint / 'assets/local/tube_classification'
    path.mkdir(parents=True)
    # Training action quantiles are DELTAS, deliberately much smaller than the
    # absolute positions returned by the fake OpenPI policy.
    fields = dict(mean=[0.] * 8, std=[1.] * 8, q01=[-.01] * 8, q99=[.01] * 8)
    (path / 'norm_stats.json').write_text(json.dumps({'norm_stats': {'state': fields, 'actions': fields}}))
    args = runner.build_parser().parse_args(['--arm-mode', 'single', '--checkpoint', str(root), '--no-show'])
    config = SimpleNamespace(ARM_LIMITS={name: (-2., 2.) for name in wire.JOINT_NAMES[:7]})
    resolved, stats, contract = wire.load_contract(root)
    return args, config, contract


class Connection:
    def __init__(self, contract):
        self.metadata = {'r1arm_contract': contract}
        self.calls, self.closed = [], False
    def infer(self, obs):
        self.calls.append(obs)
        actions = np.full((50, 8), .2)
        actions[:, 0] = np.arange(50) / 100
        actions[:, -1] = .01
        return {'actions': actions, 'server_timing': {'infer_ms': 1.}}
    def close(self):
        self.closed = True


def frame(state=None):
    return dict(state=np.zeros(8) if state is None else state,
                head=np.zeros((480, 640, 3), dtype=np.uint8),
                wrist=np.full((480, 640, 3), 123, dtype=np.uint8), task=wire.PROMPT, source='live')


def test_checkpoint_resolution_and_asset_fingerprint(setup, tmp_path):
    args, config, contract = setup
    assert wire.resolve_checkpoint(args.checkpoint).name == '29999'
    # An incomplete newer copy must not hide a complete checkpoint.
    (args.checkpoint / '30000').mkdir()
    assert wire.resolve_checkpoint(args.checkpoint).name == '29999'
    with pytest.raises(FileNotFoundError):
        wire.resolve_checkpoint(tmp_path / 'absent')
    assert len(contract['checkpoint_fingerprint']) == 64


@pytest.mark.parametrize('mode,failure', [('execute', False), ('observe', False), ('execute', True)])
@pytest.mark.parametrize('pause', [False, True])
@pytest.mark.parametrize('chunk_steps', [1, 2])
def test_dual_dataset_hardware_uses_live_state_and_recorded_images(setup, tmp_path, monkeypatch, mode, failure, pause, chunk_steps):
    args, config, _ = setup
    args.arm_mode, args.mode, args.observation_source = 'dual', mode, 'dataset'
    args.dataset_state_source, args.dataset_root = 'live', tmp_path
    args.auto_start, args.execute_chunk_steps, args.max_frames = not pause, chunk_steps, 3
    args.show = True
    stats_path = args.checkpoint / '29999/assets/local/tube_classification/norm_stats.json'
    fields = dict(mean=[0.] * 16, std=[1.] * 16, q01=[-.01] * 16, q99=[.01] * 16)
    stats_path.write_text(json.dumps({'norm_stats': {'state': fields, 'actions': fields}}))
    _, _, contract = wire.load_contract(args.checkpoint, arm_mode='dual')
    connection = Connection(contract)
    def infer(observation):
        connection.calls.append(observation)
        if failure:
            raise RuntimeError('dual inference failed')
        return {'actions': np.tile(np.r_[np.full(7, .2), .01, np.full(7, -.2), .02], (50, 1))}
    connection.infer = infer
    policy = runner.R1ArmPi05(args, config, connection)
    requested, preview_frames, confirmed = [], [], []
    class Source:
        path, fps = 'dual-recording', 30.
        def __len__(self): return 3
        def frame(self, index):
            requested.append(index)
            return dict(state=np.full(16, .1), action=np.full(16, .7), frame_index=index,
                        task='recorded tea task', head=np.full((480, 640, 3), 11, np.uint8),
                        wrist_left=np.full((480, 640, 3), 22, np.uint8),
                        wrist=np.full((480, 640, 3), 33, np.uint8))
    layout = SimpleNamespace(calibration=tmp_path / 'calibration.txt')
    layout.calibration.write_text('fake calibration')
    profiles = {side: SimpleNamespace(arm_side=side, port=side) for side in ('right', 'left')}
    monkeypatch.setattr(runner, 'dual_arm_profiles', lambda args: (profiles, dict(right=layout, left=layout)))
    modules = SimpleNamespace(sdk=SimpleNamespace(validate_arm_port=lambda port: None,
                                                  validate_calibration_file=lambda path: None))
    monkeypatch.setattr(runner.hw, 'load_r1arm_modules', lambda *args, **kwargs: modules)
    monkeypatch.setattr(runner, 'confirm_dual_hardware', lambda *args: confirmed.append(True))
    monkeypatch.setattr(runner.hw, 'LatestOpenCVCamera', lambda *args, **kwargs: pytest.fail('Live camera opened'))
    robots, targets, holds = {}, {'right': [], 'left': []}, []
    class Arm:
        _last_gripper_target = .01
        def __init__(self, modules, layout, options, execute, **kwargs):
            self.side, self.execute, self.closed = options.arm_side, execute, False
            robots[self.side] = self
        def start(self): pass
        def observation(self):
            value = -.01 if self.side == 'right' else -.02
            return np.r_[np.full(7, value), .01]
        def set_policy_target(self, target, **kwargs):
            if kwargs.get('chunk_id') is None:
                holds.append((self.side, target.copy()))
            elif self.execute:
                targets[self.side].append(target.copy())
        def close(self): self.closed = True
    class Dual:
        def __init__(self, modules, layouts, options, execute, **kwargs):
            self.arms = {}
            for side in ('right', 'left'):
                profile = SimpleNamespace(arm_side=side)
                self.arms[side] = Arm(modules, layouts[side], profile, execute)
            self.closed = False
        def start(self): pass
        def observation(self): return np.concatenate([self.arms[s].observation() for s in ('right','left')])
        def set_policy_target(self, action, **kwargs):
            for side, part in zip(('right','left'), np.asarray(action).reshape(2,8)):
                self.arms[side].set_policy_target(part, **kwargs)
        def hold(self): holds.append(True)
        @property
        def _last_gripper_target(self): return [self.arms[s]._last_gripper_target for s in ('right','left')]
        def close(self):
            self.closed=True
            for arm in self.arms.values(): arm.close()
    monkeypatch.setattr(runner, 'DualArmHardware', Dual)
    monkeypatch.setattr(runner.hw, 'R1ArmHardware', Arm)
    keys = iter([None, 'continuous', 'hold', None, 'continuous', None, None])
    monkeypatch.setattr(runner.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(runner, 'EvalKeyboard', lambda: SimpleNamespace(
        start=lambda: None, poll=lambda: next(keys) if pause else None, close=lambda: None))
    preview_closed = []
    monkeypatch.setattr(runner.hw, 'CameraPreview', lambda *args, **kwargs: SimpleNamespace(
        start=lambda: None, update_images=lambda images: preview_frames.append(images),
        close=lambda: preview_closed.append(True)))
    monkeypatch.setattr(runner.time, 'sleep', lambda *args: None)
    monkeypatch.setattr(runner.signal, 'signal', lambda *args: None)
    recorder = runner.hw.RunLog(tmp_path / 'dual_logs', {})
    with pytest.raises(RuntimeError, match='dual inference failed') if failure else contextlib.nullcontext():
        with recorder:
            runner.deploy(args, policy, recorder, source=Source())
    assert confirmed == [True]
    assert all(arm.closed for arm in robots.values()) and preview_closed == [True]
    for observation in connection.calls:
        np.testing.assert_allclose(observation['state'], np.r_[np.full(7, -.01), .01, np.full(7, -.02), .01])
        for role, value in (('head_left', 11), ('wrist_left', 22), ('wrist_right', 33)):
            assert np.all(observation['images'][role] == value)
    assert all(np.all(images['wrist_left'] == 22) for images in preview_frames)
    if not failure:
        assert requested == [0, 0, 1, 2]
        assert len(connection.calls) == (3 if chunk_steps == 1 else 2)
        assert bool(holds) == pause
        assert all(len(values) == (3 if mode == 'execute' else 0) for values in targets.values())
        for side, value, grip in (('right', .2, .01), ('left', -.2, .02)):
            for target in targets[side]:
                np.testing.assert_allclose(target, np.r_[np.full(7, value), grip])
        rows = [json.loads(line) for line in (recorder.path / 'policy_steps.jsonl').read_text().splitlines()]
        assert [row['dataset_offset'] for row in rows] == [0, 1, 2]
        assert [row['chunk_step'] for row in rows] == ([0, 0, 0] if chunk_steps == 1 else
                                                      [0, 0, 1] if pause else [0, 1, 0])
        for row in rows:
            assert row['state_source'] == 'live'
            assert row['state'] == row['robot_state']
            assert row['recorded_state'] == [.1] * 16
            assert row['gt'] == [.7] * 16
            assert row['target'] != row['gt']
    policy.close()


@pytest.mark.parametrize('fault', ['recorded_state', 'missing_camera'])
def test_dual_dataset_preflight_rejects_invalid_input_before_sdk_loading(tmp_path, monkeypatch, fault):
    args = runner.build_parser().parse_args([
        '--arm-mode', 'dual', '--mode', 'execute', '--observation-source', 'dataset',
        '--dataset-root', str(tmp_path), '--dataset-state-source', 'live',
    ])
    class Source:
        def __len__(self): return 1
        def frame(self, index):
            return dict(frame(np.zeros(16)))
    monkeypatch.setattr(runner.hw, 'load_r1arm_modules', lambda *args, **kwargs: pytest.fail('SDK loaded'))
    if fault == 'recorded_state':
        args.dataset_state_source = 'dataset'
    with pytest.raises(ValueError, match='requires --dataset-state-source live|wrist_left is required'):
        runner.deploy(args, None, None, source=Source())


def test_dual_dataset_argument_validation_requires_live_hardware_state(tmp_path):
    args = runner.build_parser().parse_args([
        '--arm-mode', 'dual', '--mode', 'execute', '--observation-source', 'dataset',
        '--dataset-root', str(tmp_path), '--dataset-state-source', 'live',
        '--head-camera', '/nonexistent-head', '--left-wrist-camera', '/nonexistent-left',
        '--right-wrist-camera', '/nonexistent-right',
    ])
    runner.validate_args(args)
    args.dataset_state_source = 'dataset'
    with pytest.raises(ValueError, match='requires --dataset-state-source live'):
        runner.validate_args(args)


def test_wire_and_model_camera_mapping_keeps_rgb_and_masks_left_camera():
    f = frame()
    obs = wire.observation(f['state'], f['head'], f['wrist'])
    assert obs['state'].dtype == np.float32 and obs['state'].shape == (8,)
    assert set(obs['images']) == {'head_left', 'wrist_right'}
    result = R1ArmInputs()(obs)
    np.testing.assert_array_equal(result['image']['base_0_rgb'], f['head'])
    np.testing.assert_array_equal(result['image']['right_wrist_0_rgb'], f['wrist'])
    assert result['image_mask']['left_wrist_0_rgb'] == False
    assert not result['image']['left_wrist_0_rgb'].any()
    assert result['prompt'] == wire.PROMPT
    assert R1ArmOutputs()({'actions': np.zeros((50, 32))})['actions'].shape == (50, 8)


def test_dual_checkpoint_contract_and_three_camera_transform(tmp_path):
    root = tmp_path / 'dual-weights'
    checkpoint = root / '29999'
    (checkpoint / 'params').mkdir(parents=True)
    (checkpoint / 'params/_METADATA').write_text('{}')
    (checkpoint / 'params/manifest.ocdbt').write_bytes(b'dual-manifest')
    asset = checkpoint / 'assets/local/FIne_tube_V2_total'
    asset.mkdir(parents=True)
    fields = dict(mean=[0.] * 16, std=[1.] * 16, q01=[-.01] * 16, q99=[.01] * 16)
    (asset / 'norm_stats.json').write_text(json.dumps({'norm_stats': {'state': fields, 'actions': fields}}))
    resolved, stats, contract = wire.load_contract(root, 'local/FIne_tube_V2_total', 'dual')
    assert resolved == checkpoint and contract['action_dim'] == 16
    assert contract['train_config'] == 'pi05_r1arm_dual_lora'
    assert contract['joint_names'] == list(wire.DUAL_JOINT_NAMES)
    assert contract['camera_map'] == wire.DUAL_CAMERA_MAP
    expected_mask = (True, True, True, True, True, True, True, False,
                     True, True, True, True, True, True, True, False)
    assert wire.delta_action_mask('dual') == expected_mask
    assert contract['delta_action_mask'] == list(expected_mask)
    images = [np.full((480, 640, 3), fill, dtype=np.uint8) for fill in (10, 20, 30)]
    obs = wire.observation(np.zeros(16), images[0], images[2], wrist_left=images[1], arm_mode='dual')
    mapped = R1ArmInputs('dual')(obs)
    assert set(obs['images']) == {'head_left', 'wrist_left', 'wrist_right'}
    np.testing.assert_array_equal(mapped['image']['left_wrist_0_rgb'], images[1])
    np.testing.assert_array_equal(mapped['image']['right_wrist_0_rgb'], images[2])
    assert mapped['image_mask']['left_wrist_0_rgb'] and mapped['image_mask']['right_wrist_0_rgb']
    assert R1ArmOutputs(16)({'actions': np.zeros((50, 32))})['actions'].shape == (50, 16)
    assert wire.absolute_actions({'actions': np.zeros((50, 16))}, 'dual').shape == (50, 16)


def test_dual_policy_preserves_right_then_left_action_order(tmp_path):
    root = tmp_path / 'dual-weights'
    checkpoint = root / '29999'
    (checkpoint / 'params').mkdir(parents=True)
    (checkpoint / 'params/_METADATA').write_text('{}')
    (checkpoint / 'params/manifest.ocdbt').write_bytes(b'dual-manifest')
    asset = checkpoint / 'assets/local/FIne_tube_V2_total'
    asset.mkdir(parents=True)
    fields = dict(mean=[0.] * 16, std=[1.] * 16, q01=[-.01] * 16, q99=[.01] * 16)
    (asset / 'norm_stats.json').write_text(json.dumps({'norm_stats': {'state': fields, 'actions': fields}}))
    args = runner.build_parser().parse_args(['--arm-mode', 'dual', '--asset-id', 'local/FIne_tube_V2_total',
                                              '--checkpoint', str(root), '--no-show'])
    resolved, _, contract = wire.load_contract(root, args.asset_id, 'dual')
    args.execute_chunk_steps = 1
    class DualConnection(Connection):
        def infer(self, obs):
            self.calls.append(obs)
            return {'actions': np.tile(np.arange(16, dtype=float), (50, 1))}
    connection = DualConnection(contract)
    config = SimpleNamespace(ARM_LIMITS={name: (-20., 20.) for name in wire.ARM_JOINT_NAMES[:7]})
    policy = runner.R1ArmPi05(args, config, connection)
    f = dict(state=np.zeros(16), head=np.zeros((480, 640, 3), dtype=np.uint8),
             wrist_left=np.ones((480, 640, 3), dtype=np.uint8),
             wrist=np.full((480, 640, 3), 2, dtype=np.uint8), task=wire.PROMPT)
    selected = policy.select(f)
    np.testing.assert_array_equal(selected['target'], np.r_[np.arange(7), runner.hw.DEX1_SIM_OPEN,
                                                             np.arange(8, 15), runner.hw.DEX1_SIM_OPEN])
    assert connection.calls[0]['state'].shape == (16,)
    assert set(connection.calls[0]['images']) == {'head_left', 'wrist_left', 'wrist_right'}
    policy.close()


def test_queue_uses_absolute_actions_without_adding_state_or_delta_clipping(setup):
    args, config, contract = setup
    args.execute_chunk_steps = 3
    connection = Connection(contract)
    policy = runner.R1ArmPi05(args, config, connection)
    for i in range(3):
        selected = policy.select(frame(np.full(8, 1.)))
        assert selected['chunk_step'] == i
        assert selected['chunk_id'] == 0
        assert selected['target'][1] == .2
        assert selected['raw_chunk'] is not None if i == 0 else selected['raw_chunk'] is None
    assert len(connection.calls) == 1
    fourth = policy.select(frame())
    assert len(connection.calls) == 2 and fourth['chunk_id'] == 1
    policy.reset()
    restarted = policy.select(frame())
    assert restarted['chunk_step'] == 0 and restarted['chunk_id'] == 2
    policy.close()
    assert connection.closed


def test_physical_action_clipping_is_logged_separately_from_server_output(setup):
    args, config, contract = setup
    connection = Connection(contract)
    def infer(obs):
        actions = np.full((50, 8), 10.)
        return {'actions': actions}
    connection.infer = infer
    selected = runner.R1ArmPi05(args, config, connection).select(frame())
    np.testing.assert_array_equal(selected['raw'], np.full(8, 10.))
    np.testing.assert_allclose(selected['target'], np.r_[np.full(7, 2.), runner.hw.DEX1_SIM_OPEN])


@pytest.mark.parametrize('key,value', [('action_space', 'delta'), ('joint_names', list(reversed(wire.JOINT_NAMES))),
                                      ('checkpoint_fingerprint', 'wrong'), ('action_horizon', 24)])
def test_incompatible_server_rejected_before_hardware(setup, key, value):
    args, config, contract = setup
    connection = Connection({**contract, key: value})
    with pytest.raises(ValueError, match='contract mismatch'):
        runner.R1ArmPi05(args, config, connection)
    assert connection.closed


@pytest.mark.parametrize('shape', [(50, 32), (1, 50, 8), (24, 8), (8,)])
def test_padded_or_incomplete_actions_are_not_silently_truncated(shape):
    with pytest.raises(ValueError, match='absolute OpenPI actions'):
        wire.absolute_actions({'actions': np.zeros(shape)})


def test_nonfinite_actions_are_rejected():
    with pytest.raises(ValueError, match='finite absolute'):
        wire.absolute_actions({'actions': np.full((50, 8), np.nan)})


def test_single_arm_wrist_camera_default_matches_local_right_wrist():
    args = runner.build_parser().parse_args([])
    assert args.wrist_camera == 'JR0002'
    assert args.wrist_fourcc == 'MJPG'
    assert runner.build_parser().parse_args(['--wrist-fourcc', 'MJPG']).wrist_fourcc == 'MJPG'


@pytest.mark.parametrize('mode,failure', [('execute', False), ('observe', False), ('execute', True)])
def test_deployment_uses_shared_hardware_and_cleans_up(setup, tmp_path, monkeypatch, mode, failure):
    args, config, contract = setup
    args.head_camera = '/tmp/fake-head-camera'
    args.wrist_camera = '/tmp/fake-wrist-camera'
    args.head_camera_spec = 'fake-head-spec'
    args.mode, args.auto_start, args.max_frames = mode, True, 4
    connection = Connection(contract)
    if failure:
        connection.infer = lambda obs: (_ for _ in ()).throw(RuntimeError('server disconnected'))
    policy = runner.R1ArmPi05(args, config, connection)
    calibration = tmp_path / 'calibration.txt'
    calibration.write_text('fake calibration')
    layout = SimpleNamespace(calibration=calibration, validate=lambda: None)
    monkeypatch.setattr(runner.hw.SdkLayout, 'from_args', lambda args: layout)
    monkeypatch.setattr(runner.hw, 'load_r1arm_modules', lambda *a, **kw: None)
    monkeypatch.setattr(runner.hw, 'confirm_hardware', lambda *a: None)
    monkeypatch.setattr(runner.hw, 'warn_camera_roles', lambda *a, **kw: pytest.fail('stale V4L role check used for teleop camera'))
    cameras, robots, targets = [], [], []
    class Camera:
        def __init__(self, *a, **kw):
            self.closed = False
            cameras.append(self)
        def wait(self, *a): pass
        def latest_with_timestamp(self, *a):
            return frame()['head'], runner.time.monotonic()
        def close(self): self.closed = True
    class Robot:
        _last_gripper_target = 0.
        def __init__(self, *a, execute, **kw):
            self.execute, self.closed = execute, False
            robots.append(self)
        def start(self): pass
        def observation(self): return np.zeros(8)
        def set_policy_target(self, action, **context):
            if self.execute: targets.append(action.copy())
        def close(self): self.closed = True
    monkeypatch.setattr(runner.hw, 'LatestOpenCVCamera', Camera)
    monkeypatch.setattr(runner.hw, 'LatestTeleopCamera', Camera)
    monkeypatch.setattr(runner.hw, 'R1ArmHardware', Robot)
    monkeypatch.setattr(runner, 'EvalKeyboard', lambda: SimpleNamespace(start=lambda: None, poll=lambda: None, close=lambda: None))
    monkeypatch.setattr(runner.time, 'sleep', lambda *a: None)
    monkeypatch.setattr(runner.signal, 'signal', lambda *a: None)
    recorder = runner.hw.RunLog(tmp_path / 'logs', {})
    with pytest.raises(RuntimeError, match='server disconnected') if failure else contextlib.nullcontext():
        with recorder:
            runner.deploy(args, policy, recorder)
    assert robots[0].closed and all(c.closed for c in cameras)
    if not failure:
        rows = [json.loads(line) for line in (recorder.path / 'policy_steps.jsonl').read_text().splitlines()]
        assert len(rows) == 4
        assert len(targets) == (4 if mode == 'execute' else 0)
        assert all(row['policy_command_enabled'] == (mode == 'execute') for row in rows)
        assert [row['chunk_step'] for row in rows] == list(range(4))
        raw = np.load(recorder.path / 'chunks/chunk_000000.npz')['raw']
        assert raw.shape == (50, 8)


def test_check_mode_never_opens_cameras_serial_dds_or_dataset(setup, monkeypatch):
    args, config, contract = setup
    connection = Connection(contract)
    monkeypatch.setattr(runner.hw, '_load_file_module', lambda *a: config)
    monkeypatch.setattr(runner, 'OpenPIConnection', lambda *a: connection)
    def forbidden(*a, **kw): pytest.fail('Check mode touched hardware')
    monkeypatch.setattr(runner.hw, 'load_r1arm_modules', forbidden)
    monkeypatch.setattr(runner.hw, 'LatestOpenCVCamera', forbidden)
    monkeypatch.setattr(runner.hw, 'R1ArmHardware', forbidden)
    runner.run(args)
    assert connection.closed and len(connection.calls) == 1


@pytest.mark.parametrize('steps', [0, 51])
def test_execution_horizon_cannot_exceed_checkpoint(setup, steps):
    args, config, contract = setup
    args.execute_chunk_steps = steps
    with pytest.raises(ValueError, match='between 1 and 50'):
        runner.validate_args(args)


@pytest.mark.parametrize('state_source', ['dataset', 'live'])
@pytest.mark.parametrize('mode,failure', [('execute', False), ('observe', False), ('execute', True)])
def test_recorded_observations_drive_predictions_without_live_cameras(setup, tmp_path, monkeypatch, state_source, mode, failure):
    args, config, contract = setup
    args.mode, args.observation_source, args.dataset_state_source = mode, 'dataset', state_source
    args.auto_start, args.execute_chunk_steps, args.max_frames, args.start_frame = True, 1, 3, 2
    args.dataset_root = tmp_path
    connection = Connection(contract)
    if failure:
        connection.infer = lambda obs: (_ for _ in ()).throw(RuntimeError('recorded inference failed'))
    policy = runner.R1ArmPi05(args, config, connection)
    requested = []
    class Source:
        path, fps = 'recorded-source', 30.
        def __len__(self): return 5
        def frame(self, index):
            requested.append(index)
            recorded = np.full(8, .01 * index)
            recorded[-1] = .01
            return dict(frame(recorded), action=np.full(8, .7), frame_index=100 + index, episode_index=7)
    calibration = tmp_path / 'calibration.txt'
    calibration.write_text('fake')
    layout = SimpleNamespace(calibration=calibration, validate=lambda: None)
    monkeypatch.setattr(runner.hw.SdkLayout, 'from_args', lambda args: layout)
    monkeypatch.setattr(runner.hw, 'load_r1arm_modules', lambda *a, **kw: None)
    monkeypatch.setattr(runner.hw, 'confirm_hardware', lambda *a: None)
    monkeypatch.setattr(runner.hw, 'LatestOpenCVCamera', lambda *a, **kw: pytest.fail('Recorded deployment opened a live camera'))
    robots, targets = [], []
    class Robot:
        _last_gripper_target = 0.
        def __init__(self, *a, execute, **kw):
            self.execute, self.closed = execute, False
            robots.append(self)
        def start(self): pass
        def observation(self): return np.full(8, -.01)
        def set_policy_target(self, target, **context):
            if self.execute: targets.append(target.copy())
        def close(self): self.closed = True
    monkeypatch.setattr(runner.hw, 'R1ArmHardware', Robot)
    monkeypatch.setattr(runner, 'EvalKeyboard', lambda: SimpleNamespace(start=lambda: None, poll=lambda: None, close=lambda: None))
    monkeypatch.setattr(runner.time, 'sleep', lambda *a: None)
    monkeypatch.setattr(runner.signal, 'signal', lambda *a: None)
    recorder = runner.hw.RunLog(tmp_path / 'recorded_logs', {})
    with pytest.raises(RuntimeError, match='recorded inference failed') if failure else contextlib.nullcontext():
        with recorder:
            runner.deploy(args, policy, recorder, source=Source())
    assert robots[0].closed
    if not failure:
        assert requested == [2, 3, 4]
        assert len(targets) == (3 if mode == 'execute' else 0)
        rows = [json.loads(line) for line in (recorder.path / 'policy_steps.jsonl').read_text().splitlines()]
        assert [r['frame_index'] for r in rows] == [102, 103, 104]
        assert [r['dataset_offset'] for r in rows] == [2, 3, 4]
        for index, row, obs in zip(requested, rows, connection.calls):
            recorded = np.full(8, index * .01)
            recorded[-1] = .01
            expected = recorded if state_source == 'dataset' else np.full(8, -.01)
            np.testing.assert_allclose(obs['state'], expected)
            np.testing.assert_allclose(row['state'], expected)
            np.testing.assert_allclose(row['robot_state'], np.full(8, -.01))
            np.testing.assert_allclose(row['recorded_state'], recorded)
            np.testing.assert_allclose(row['gt'], np.full(8, .7))
            assert row['target'] != row['gt']


def test_dataset_cursor_freezes_during_hold_and_resumes_same_frame(setup, tmp_path, monkeypatch):
    args, config, contract = setup
    args.mode, args.observation_source = 'execute', 'dataset'
    args.auto_start, args.execute_chunk_steps, args.max_frames = False, 1, 3
    connection = Connection(contract)
    policy = runner.R1ArmPi05(args, config, connection)
    requested, executed = [], []
    class Source:
        path, fps = 'recording', 30.
        def __len__(self): return 3
        def frame(self, index):
            requested.append(index)
            return dict(frame(), action=np.zeros(8), frame_index=index)
    calibration = tmp_path / 'calibration.txt'
    calibration.write_text('fake')
    monkeypatch.setattr(runner.hw.SdkLayout, 'from_args', lambda args: SimpleNamespace(calibration=calibration, validate=lambda: None))
    monkeypatch.setattr(runner.hw, 'load_r1arm_modules', lambda *a, **kw: None)
    monkeypatch.setattr(runner.hw, 'confirm_hardware', lambda *a: None)
    monkeypatch.setattr(runner.hw, 'LatestOpenCVCamera', lambda *a, **kw: pytest.fail('Camera opened'))
    monkeypatch.setattr(runner.sys.stdin, 'isatty', lambda: True)
    keys = iter([None, 'continuous', 'hold', None, 'continuous', None])
    monkeypatch.setattr(runner, 'EvalKeyboard', lambda: SimpleNamespace(start=lambda: None, close=lambda: None, poll=lambda: next(keys)))
    class Robot:
        _last_gripper_target = 0.
        def __init__(self, *a, **kw): pass
        def start(self): pass
        def close(self): pass
        def observation(self): return np.zeros(8)
        def set_policy_target(self, target, **context):
            if context: executed.append(context)
    monkeypatch.setattr(runner.hw, 'R1ArmHardware', Robot)
    monkeypatch.setattr(runner.time, 'sleep', lambda *a: None)
    monkeypatch.setattr(runner.signal, 'signal', lambda *a: None)
    runner.deploy(args, policy, None, source=Source())
    assert requested == [0, 1, 2]
    assert len(executed) == len(connection.calls) == 3
    assert [item['chunk_id'] for item in executed] == [0, 1, 2]


def test_recorded_mode_does_not_require_camera_devices(setup, tmp_path):
    args, config, contract = setup
    args.mode, args.observation_source, args.dataset_root = 'execute', 'dataset', tmp_path
    args.head_camera = args.wrist_camera = '/nonexistent-camera'
    runner.validate_args(args)
    args.dataset_root = None
    with pytest.raises(ValueError, match='existing --dataset-root'):
        runner.validate_args(args)
