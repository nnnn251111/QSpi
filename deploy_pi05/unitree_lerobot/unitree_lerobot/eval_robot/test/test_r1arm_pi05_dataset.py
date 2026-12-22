from __future__ import annotations

import json
import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest

from unitree_lerobot.eval_robot import eval_r1_arm_pi05_dataset as offline
from unitree_lerobot.eval_robot import r1arm_pi05_contract as wire


class Episode:
    path = 'synthetic-episode'
    fps = 30.
    def __len__(self): return 23
    def vectors(self, index):
        state = np.full(8, index / 100.)
        action = np.full(8, index / 100.)
        state[7] = action[7] = .0245 if index < 10 else -.014
        return dict(state=state, action=action, frame_index=100 + index, timestamp=index / 30., episode_index=3)
    def frame(self, index):
        return dict(self.vectors(index), head=np.zeros((480, 640, 3), dtype=np.uint8),
                    wrist=np.full((480, 640, 3), 12, dtype=np.uint8), task=wire.PROMPT)


class Connection:
    def __init__(self): self.calls = []
    def infer(self, observation):
        self.calls.append(observation)
        index = round(float(observation['state'][0]) * 100)
        actions = np.repeat(((index + np.arange(50)) / 100.)[:, None], 8, axis=1)
        actions[:, 7] = np.where(index + np.arange(50) < 8, .0245, -.014)
        return {'actions': actions}


@pytest.mark.parametrize('mode,expected_calls', [('step', 20), ('chunk', 4)])
def test_metrics_align_predictions_to_recorded_frames_and_detect_early_closure(tmp_path, mode, expected_calls):
    args = offline.build_parser().parse_args(['--dataset-root', str(tmp_path), '--mode', mode,
                                             '--execute-chunk-steps', '5', '--max-frames', '20', '--no-plot'])
    connection = Connection()
    summary = offline.evaluate(Episode(), connection, args, tmp_path)
    assert len(connection.calls) == expected_calls
    assert summary['frames'] == 20
    assert summary['arm_mae_rad'] < 1e-12
    assert summary['closure_error_frames'] == -2
    assert summary['closure_error_seconds'] == pytest.approx(-2 / 30.)
    assert summary['pred_first_closed_frame'] == 108
    assert summary['gt_first_closed_frame'] == 110
    result = np.load(tmp_path / 'predictions.npz')
    np.testing.assert_array_equal(result['frame_indices'], np.arange(100, 120))
    assert result['chunks'].shape == (expected_calls, 50, 8)
    np.testing.assert_allclose(result['pred'][:, :7], result['gt'][:, :7])
    assert (tmp_path / 'preview.png').exists()
    assert json.loads((tmp_path / 'summary.json').read_text())['metric_source'] == 'raw_server_actions_without_clipping'


def test_partial_final_chunk_is_not_compared_to_padded_targets(tmp_path):
    args = offline.build_parser().parse_args(['--dataset-root', str(tmp_path), '--mode', 'chunk',
                                             '--execute-chunk-steps', '10', '--no-plot'])
    summary = offline.evaluate(Episode(), Connection(), args, tmp_path)
    saved = np.load(tmp_path / 'predictions.npz')
    assert summary['frames'] == 23
    np.testing.assert_array_equal(saved['chunk_valid_lengths'], [23, 13, 3])
    assert np.isnan(saved['chunk_gt'][-1, 3:]).all()
    np.testing.assert_array_equal(saved['frame_indices'], np.arange(100, 123))


def test_overlapping_chunk_metrics_are_rejected(tmp_path):
    args = offline.build_parser().parse_args(['--dataset-root', str(tmp_path), '--mode', 'chunk', '--stride', '1'])
    with pytest.raises(ValueError, match='double-counting'):
        offline.evaluate(Episode(), Connection(), args, tmp_path)


def test_sparse_frames_and_single_sample_noise_are_not_counted_as_sustained_closing():
    assert offline.first_closed([1., -1., 1., 1.], np.arange(4), 0., 2) is None
    assert offline.first_closed([-1., -1., -1.], [0, 2, 4], 0., 2) is None
    assert offline.first_closed([1., -1., -1.], [0, 1, 2], 0., 2) == 1


def test_chw_images_preserve_rgb_and_float_rounding():
    image = np.zeros((3, 480, 640), dtype=np.float32)
    image[0] = 1.
    image[1] = .5
    rgb = offline.rgb_uint8(image)
    np.testing.assert_array_equal(rgb[0, 0], [255, 128, 0])
    with pytest.raises(ValueError, match=r'\[0,1\]'):
        offline.rgb_uint8(np.full((480, 640, 3), 2., dtype=np.float32))


@pytest.mark.parametrize('arm_mode,dimension,joint_names', [('single', 8, wire.JOINT_NAMES),
                                                         ('dual', 16, wire.DUAL_JOINT_NAMES)])
def test_lerobot_episode_uses_local_indices_for_nonzero_episode_id(monkeypatch, tmp_path, arm_mode, dimension, joint_names):
    lerobot_dataset = pytest.importorskip('lerobot.datasets.lerobot_dataset')
    root = tmp_path / 'dataset'
    (root / 'meta').mkdir(parents=True)
    (root / 'meta/info.json').write_text('{}')
    image = np.zeros((3, 480, 640), dtype=np.float32)
    row = {offline.STATE_KEY: np.ones(dimension), offline.ACTION_KEY: np.ones(dimension) * 2,
           offline.HEAD_KEY: image, offline.WRIST_KEY: image, offline.LEFT_WRIST_KEY: image, 'episode_index': np.array(3),
           'frame_index': np.array(400), 'timestamp': np.array(0.), 'task': 'dataset task'}
    class Dataset:
        def __init__(self, **kwargs):
            assert kwargs['episodes'] == [3]
            self.hf_dataset = [row]
            self.meta = SimpleNamespace(fps=30., features={
                offline.STATE_KEY: {'shape': [dimension], 'names': list(joint_names)},
                offline.ACTION_KEY: {'shape': [dimension], 'names': list(joint_names)},
                offline.HEAD_KEY: {}, offline.WRIST_KEY: {}, offline.LEFT_WRIST_KEY: {},
            })
        def __len__(self): return 1
        def __getitem__(self, index):
            assert index == 0
            return self.hf_dataset[index]
    monkeypatch.setattr(lerobot_dataset, 'LeRobotDataset', Dataset)
    episode = offline.LeRobotEpisode(root, 'local/test', 3, arm_mode=arm_mode)
    assert episode.frame(0)['frame_index'] == 400
    assert episode.frame(0)['task'] == 'dataset task'
    assert episode.vectors(0)['episode_index'] == 3
    assert episode.frame(0)['state'].shape == (dimension,)
    assert ('wrist_left' in episode.frame(0)) == (arm_mode == 'dual')


def test_offline_client_has_no_hardware_dependency():
    import subprocess
    import sys
    # Check actual import behavior in a fresh interpreter, including CLI setup.
    subprocess.run([sys.executable, '-c', '''
import sys
from unitree_lerobot.eval_robot import eval_r1_arm_pi05_dataset as runner
runner.build_parser().parse_args(['--dataset-root', '/tmp'])
assert not any(name.endswith(('r1arm_hardware', 'eval_r1_arm_pi05')) for name in sys.modules)
'''], check=True)


@pytest.mark.parametrize('mode,steps', [('step', 1), ('chunk', 5)])
@pytest.mark.parametrize('execution,failure', [('execute', False), ('observe', False), ('execute', True)])
@pytest.mark.parametrize('arm_mode', ['single', 'dual'])
def test_dataset_entrypoint_routes_to_hardware_and_closes_policy(tmp_path, monkeypatch, mode, steps, execution, failure, arm_mode):
    from unitree_lerobot.eval_robot import eval_r1_arm_pi05 as deployment
    args = offline.build_parser().parse_args([
        '--dataset-root', str(tmp_path), '--mode', mode, '--execution', execution,
        '--execute-chunk-steps', '5', '--no-save-log', '--no-show', '--auto-start',
        '--start-frame', '2', '--max-frames', '3', '--port', '/dev/test-arm',
        '--dds-interface', 'test-dds', '--frequency', '30' if arm_mode == 'dual' else '20',
        '--arm-mode', arm_mode, '--dataset-state-source', 'live' if arm_mode == 'dual' else 'dataset',
    ])
    source = DualEpisode() if arm_mode == 'dual' else Episode()
    monkeypatch.setattr(offline, 'open_episode', lambda options: source)
    def load_config(name, path):
        assert path == args.teleop_root.resolve() / 'robot/r1arm_config.py'
        return object()
    monkeypatch.setattr(deployment.hw, '_load_file_module', load_config)
    closed, calls = [], []
    policy = SimpleNamespace(check_state=lambda state: None, close=lambda: closed.append(True))
    monkeypatch.setattr(deployment, 'R1ArmPi05', lambda *a: policy)
    def deploy(options, selected_policy, log, source):
        calls.append(options)
        assert selected_policy is policy
        assert source is source_episode
        assert log is None
        assert options.observation_source == 'dataset'
        assert options.dataset_state_source == ('live' if arm_mode == 'dual' else 'dataset')
        assert options.arm_mode == arm_mode
        assert options.mode == execution
        assert options.execute_chunk_steps == steps
        assert options.task is None  # Preserve prompt read from each dataset frame.
        assert (options.start_frame, options.max_frames) == (2, 3)
        assert (options.port, options.dds_interface, options.frequency) == ('/dev/test-arm', 'test-dds', 30. if arm_mode == 'dual' else 20.)
        if failure:
            raise RuntimeError('hardware failed')
    source_episode = source
    monkeypatch.setattr(deployment, 'deploy', deploy)
    if failure:
        with pytest.raises(RuntimeError, match='hardware failed'):
            offline.run(args)
    else:
        offline.run(args)
    assert len(calls) == 1
    assert closed == [True]


def test_hardware_playback_rejects_sparse_stride_before_opening_robot(tmp_path):
    args = offline.build_parser().parse_args([
        '--dataset-root', str(tmp_path), '--execute', '--mode', 'chunk', '--stride', '100',
    ])
    assert args.execution == 'execute'
    with pytest.raises(ValueError, match='contiguous frames'):
        offline.run(args)


class DualEpisode(Episode):
    def vectors(self, index):
        right = super().vectors(index)
        left_state, left_action = right['state'].copy(), right['action'].copy()
        left_state[:7] += .2
        left_action[:7] += .2
        left_state[7] = left_action[7] = .0245 if index < 15 else -.014
        return dict(right, state=np.r_[right['state'], left_state], action=np.r_[right['action'], left_action])

    def frame(self, index):
        return dict(super().frame(index), wrist_left=np.full((480, 640, 3), 34, dtype=np.uint8))


class DualConnection(Connection):
    def infer(self, observation):
        right = super().infer(observation)['actions']
        index = round(float(observation['state'][0]) * 100)
        left = right.copy()
        left[:, :7] += .3
        left[:, 7] = np.where(index + np.arange(50) < 17, .0245, -.014)
        return {'actions': np.concatenate([right, left], axis=1)}


@pytest.mark.parametrize('mode', ['step', 'chunk'])
def test_dual_metrics_and_three_camera_mapping(tmp_path, mode):
    args = offline.build_parser().parse_args([
        '--dataset-root', str(tmp_path), '--arm-mode', 'dual', '--mode', mode,
        '--execute-chunk-steps', '5', '--max-frames', '20', '--no-plot',
    ])
    connection = DualConnection()
    summary = offline.evaluate(DualEpisode(), connection, args, tmp_path)
    assert summary['right_arm_mae_rad'] == pytest.approx(0, abs=1e-12)
    assert summary['left_arm_mae_rad'] == pytest.approx(.1)
    assert summary['arm_mae_rad'] == pytest.approx(.05)
    assert summary['right_closure_error_frames'] == -2
    assert summary['left_closure_error_frames'] == 2
    assert summary['joint_names'] == list(wire.DUAL_JOINT_NAMES)
    assert len(summary['per_joint_mae']) == 16
    for observation in connection.calls:
        assert observation['state'].shape == (16,)
        assert set(observation['images']) == {'head_left', 'wrist_left', 'wrist_right'}
        assert np.all(observation['images']['wrist_left'] == 34)
        assert np.all(observation['images']['wrist_right'] == 12)
    result = np.load(tmp_path / 'predictions.npz')
    assert result['chunks'].shape[1:] == (50, 16)
    assert np.isnan(result['chunk_gt'][-1, result['chunk_valid_lengths'][-1]:]).all()
    assert len((tmp_path / 'predictions.csv').read_text().splitlines()[0].split(',')) == 52
    from PIL import Image
    with Image.open(tmp_path / 'preview.png') as preview:
        assert preview.size == (1920, 480)


def write_dual_mcap(path, fault=None):
    from mcap.writer import Writer
    from PIL import Image
    metadata = dict(info={'format': 'r1arm_dual_real_mcap_json_v2', 'frequency_hz': 30.,
                          'camera_order': list(offline.DUAL_CAMERAS.values())},
                    config={'dual_arm': True, 'state_dim': 16, 'action_dim': 16,
                            'joint_names': list(wire.DUAL_JOINT_NAMES)}, text={'goal': 'make tea'})
    source = DualEpisode()
    sample = source.vectors(0)
    groups = {}
    for group, full_key, grip_key, alias in (('states', 'joint_state', 'hand_state', 'robot_q_current'),
                                            ('actions', 'action', 'hand_cmd', 'robot_q_desired')):
        vector = sample['state' if group == 'states' else 'action']
        groups[group] = {full_key: vector.tolist(), alias: vector.tolist(),
                         'arms': vector[np.r_[0:7, 8:15]].tolist(), grip_key: vector[[7, 15]].tolist()}
    colors = {}
    for camera_index, key in enumerate(offline.DUAL_CAMERAS.values()):
        buffer = io.BytesIO()
        Image.new('RGB', (640, 480), (camera_index * 70, 20, 30)).save(buffer, format='PNG')
        colors[key] = dict(encoding='png', height=480, width=640, channels=3,
                           data=base64.b64encode(buffer.getvalue()).decode())
    payload = dict(idx=0, sample_time_ns=100, record_segment=0, colors=colors, **groups)
    if fault == 'joint_order':
        metadata['config']['joint_names'].reverse()
    elif fault == 'alias':
        payload['actions']['robot_q_desired'][14] += 1
    elif fault == 'arms':
        payload['states']['arms'][7] += 1
    elif fault == 'camera':
        del payload['colors']['color_2_wrist_left']
    elif fault == 'timestamp':
        payload['sample_time_ns'] += 1
    elif fault == 'task':
        metadata['text']['goal'] = ''
    with path.open('wb') as stream:
        writer = Writer(stream)
        writer.start()
        meta_channel = writer.register_channel('/episode/meta', 'json', 0)
        frame_channel = writer.register_channel('/whole_body/frame', 'json', 0)
        writer.add_message(meta_channel, 99, json.dumps(metadata).encode(), 99)
        writer.add_message(frame_channel, 100, json.dumps(payload).encode(), 100)
        writer.finish()


def test_dual_mcap_preserves_recorded_angles_and_camera_roles(tmp_path):
    path = tmp_path / 'episode_0047.mcap'
    write_dual_mcap(path)
    args = offline.build_parser().parse_args(['--dataset-root', str(tmp_path), '--arm-mode', 'dual'])
    episode = offline.open_episode(args)
    frame = episode.frame(0)
    assert len(episode) == 1 and episode.fps == 30
    assert frame['task'] == 'make tea'
    np.testing.assert_array_equal(frame['state'], DualEpisode().vectors(0)['state'])
    np.testing.assert_array_equal(frame['action'], DualEpisode().vectors(0)['action'])
    for role, expected_red in (('head', 0), ('wrist_left', 70), ('wrist', 140)):
        np.testing.assert_array_equal(frame[role][0, 0], [expected_red, 20, 30])


@pytest.mark.parametrize('fault,match', [('joint_order', 'joint order'), ('alias', 'disagrees'),
                                       ('arms', 'disagrees'), ('camera', 'camera'),
                                       ('timestamp', 'timestamps'), ('task', 'task is empty')])
def test_dual_mcap_rejects_invalid_contract(tmp_path, fault, match):
    path = tmp_path / 'episode.mcap'
    write_dual_mcap(path, fault)
    with pytest.raises(ValueError, match=match):
        offline.DualMcapEpisode(path)


@pytest.mark.parametrize('execution', ['execute', 'observe'])
def test_dual_dataset_hardware_requires_live_state(tmp_path, monkeypatch, execution):
    args = offline.build_parser().parse_args(['--dataset-root', str(tmp_path), '--arm-mode', 'dual',
                                             '--execution', execution])
    monkeypatch.setattr(offline, 'run_hardware', lambda args: pytest.fail('Hardware path must not be entered'))
    with pytest.raises(ValueError, match='requires --dataset-state-source live'):
        offline.run(args)


def test_dual_closure_uses_left_initial_state():
    pred = np.zeros((4, 16))
    pred[:, 7], pred[:, 15] = -.014, .0245
    result = offline.closure_comparison(pred, pred, np.arange(4), 30, 0, 3, 15)
    assert not result['prediction_initially_closed']
    assert not result['gt_initially_closed']


def test_dual_plots_include_all_joints_and_both_grippers(tmp_path):
    args = offline.build_parser().parse_args(['--dataset-root', str(tmp_path), '--arm-mode', 'dual', '--max-frames', '3'])
    offline.evaluate(DualEpisode(), DualConnection(), args, tmp_path)
    assert (tmp_path / 'joints.png').stat().st_size > 0
    assert (tmp_path / 'gripper.png').stat().st_size > 0


def test_dual_offline_run_uses_dual_contract_and_closes_connection(tmp_path, monkeypatch):
    output = tmp_path / 'results'
    args = offline.build_parser().parse_args(['--dataset-root', str(tmp_path), '--arm-mode', 'dual',
                                             '--output-dir', str(output), '--max-frames', '3', '--no-plot'])
    connection = DualConnection()
    connection.metadata = {'test': True}
    closed = []
    connection.close = lambda: closed.append(True)
    monkeypatch.setattr(offline, 'open_episode', lambda args: DualEpisode())
    monkeypatch.setattr(offline, 'OpenPIConnection', lambda args: connection)
    monkeypatch.setattr(offline, 'run_hardware', lambda args: pytest.fail('Offline evaluation cannot use hardware'))
    def load_contract(path, asset, arm_mode):
        assert arm_mode == 'dual'
        return path, {}, {'action_dim': 16}
    monkeypatch.setattr(wire, 'load_contract', load_contract)
    monkeypatch.setattr(wire, 'validate_server_metadata', lambda actual, expected: None)
    path, summary = offline.run(args)
    assert path == output and summary['frames'] == 3
    assert json.loads((output / 'run.json').read_text())['r1arm_contract']['action_dim'] == 16
    assert closed == [True]
