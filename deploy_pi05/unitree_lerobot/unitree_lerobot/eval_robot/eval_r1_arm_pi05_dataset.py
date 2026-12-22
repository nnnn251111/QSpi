#!/usr/bin/env python3
"""R1Arm Pi0.5 dataset inference with optional real robot execution.

Dataset observations are teacher-forced; predictions never replace recorded
states. Default offline mode never opens robot, serial, DDS or live cameras.
--execution execute sends predicted actions through the shared robot controller.
Uses the same OpenPI service, RGB mapping and absolute-action contract as live
Pi0.5 deployment. Reports raw predictions without hardware/quantile clipping.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import csv
from datetime import datetime
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

if __package__:
    from .r1arm_pi05_args import add_hardware_arguments
    from . import r1arm_pi05_contract as wire
    from .r1arm_openpi_client import CLIENT_SRC, OpenPIConnection
else:
    from r1arm_pi05_args import add_hardware_arguments
    import r1arm_pi05_contract as wire
    from r1arm_openpi_client import CLIENT_SRC, OpenPIConnection

WORKSPACE = Path(__file__).resolve().parents[3]
STATE_KEY, ACTION_KEY = 'observation.state', 'action'
HEAD_KEY, WRIST_KEY = 'observation.images.head_left', 'observation.images.wrist_right'
LEFT_WRIST_KEY = 'observation.images.wrist_left'
DUAL_CAMERAS = {'head': 'color_0_head_left', 'wrist_left': 'color_2_wrist_left',
                'wrist': 'color_3_wrist_right'}


def as_numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def vector8(value, label, dimension=8):
    value = as_numpy(value).astype(np.float64)
    if value.shape != (dimension,) or not np.isfinite(value).all():
        raise ValueError(f'{label} must have finite shape ({dimension},), got {value.shape}')
    return value


def rgb_uint8(value):
    image = as_numpy(value)
    if image.shape == (3, 480, 640):
        image = image.transpose(1, 2, 0)
    if image.shape != (480, 640, 3) or not np.isfinite(image).all():
        raise ValueError(f'Expected RGB image 480x640x3, got {image.shape}')
    if image.dtype != np.uint8:
        if image.min() < 0 or image.max() > 1 + 1e-6:
            raise ValueError('Floating dataset images must be in [0,1]')
        image = np.rint(image * 255).clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


class LeRobotEpisode:
    def __init__(self, root, repo_id, episode, task=None, video_backend='pyav', arm_mode='single'):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        self.path, self.episode, self.task = root, episode, task
        self.arm_mode = arm_mode
        _, self.joint_names, _, self.dimension = wire.contract_spec(arm_mode)
        if not (root / 'meta/info.json').is_file():
            raise FileNotFoundError(f'Missing LeRobot metadata: {root}/meta/info.json')
        self.dataset = LeRobotDataset(repo_id=repo_id, root=str(root), episodes=[episode], video_backend=video_backend)
        self.fps = float(self.dataset.meta.fps)
        for key in (STATE_KEY, ACTION_KEY):
            feature = self.dataset.meta.features[key]
            if tuple(feature['shape']) != (self.dimension,):
                raise ValueError(f'{key} must have shape ({self.dimension},)')
            names = feature.get('names')
            if names is not None and tuple(names) != self.joint_names:
                raise ValueError(f'{key} joint order differs from {self.joint_names}')
        for key in ((HEAD_KEY, LEFT_WRIST_KEY, WRIST_KEY) if arm_mode == 'dual' else (HEAD_KEY, WRIST_KEY)):
            if key not in self.dataset.meta.features:
                raise ValueError(f'Dataset is missing image feature {key}')
        if not len(self.dataset):
            raise ValueError(f'Episode {episode} is empty')

    def __len__(self):
        return len(self.dataset)

    def _vectors(self, step, index):
        episode = int(as_numpy(step['episode_index']).reshape(-1)[0])
        if episode != self.episode:
            raise ValueError(f'Expected episode {self.episode}, got {episode}')
        return dict(state=vector8(step[STATE_KEY], 'state', self.dimension),
                    action=vector8(step[ACTION_KEY], 'action', self.dimension),
                    frame_index=int(as_numpy(step['frame_index']).reshape(-1)[0]),
                    timestamp=float(as_numpy(step['timestamp']).reshape(-1)[0]), episode_index=episode)

    def vectors(self, index):
        # LeRobot filters hf_dataset to the selected episodes; these are LOCAL
        # indices, including episode > 0. Reading GT does not decode videos.
        return self._vectors(self.dataset.hf_dataset[index], index)

    def frame(self, index):
        step = self.dataset[index]
        task = self.task or str(step.get('task', '')).strip()
        if not task:
            raise ValueError('Dataset task is empty; provide the training prompt with --task')
        frame = dict(self._vectors(step, index), head=rgb_uint8(step[HEAD_KEY]),
                     wrist=rgb_uint8(step[WRIST_KEY]), task=task)
        if self.arm_mode == 'dual':
            frame['wrist_left'] = rgb_uint8(step[LEFT_WRIST_KEY])
        return frame


class McapEpisode:
    def __init__(self, path, task=None):
        # Reuse the exact schema, vector and JPEG validation used by the
        # existing MCAP -> LeRobot converter. Never write to the recording.
        converter_path = Path(__file__).resolve().parents[1] / 'utils/convert_r1arm_mcap_to_lerobot.py'
        spec = importlib.util.spec_from_file_location('_pi05_offline_mcap_converter', converter_path)
        converter = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = converter
        spec.loader.exec_module(converter)
        try:
            header = converter._read_header(path, task)
        except converter.ConversionError as exc:
            if task is not None or 'task is empty' not in str(exc):
                raise
            header = converter._read_header(path, wire.PROMPT)
        self.path, self.fps, self.episode, self.header, self.converter = path, float(header.fps), 0, header, converter
        self.records, self.colors = [], []
        first_time, previous_time = None, None
        for topic, log_time, payload in converter._iter_json_messages(path):
            if topic != converter.FRAME_TOPIC:
                continue
            index = payload.get('idx')
            if index != len(self.records):
                raise ValueError(f'{path}: non-contiguous frame index {index}')
            stamp = payload.get('sample_time_ns')
            if not isinstance(stamp, int) or stamp != log_time or (previous_time is not None and stamp <= previous_time):
                raise ValueError(f'{path}: invalid/non-monotonic sample timestamps')
            first_time = stamp if first_time is None else first_time
            previous_time = stamp
            state = converter._validate_flat_layout(payload['states'], 'joint_state', 'arms', 'hand_state', f'frame {index} state')
            action = converter._validate_flat_layout(payload['actions'], 'action', 'arms', 'hand_cmd', f'frame {index} action')
            for group, alias, expected in (('states', 'robot_q_current', state), ('actions', 'robot_q_desired', action)):
                if not np.allclose(converter._require_vector(payload[group], alias, 8, alias), expected, rtol=0, atol=1e-6):
                    raise ValueError(f'{path}: {alias} disagrees with the flat vector')
            self.records.append(dict(state=state, action=action, frame_index=index, timestamp=index / self.fps,
                                     source_timestamp=(stamp - first_time) / 1e9, episode_index=0,
                                     record_segment=payload.get('record_segment')))
            self.colors.append(payload['colors'])
        if not self.records:
            raise ValueError(f'{path}: no recorded frames')

    def __len__(self):
        return len(self.records)

    def vectors(self, index):
        return self.records[index]

    def frame(self, index):
        images = []
        for key in ('color_0_head_left', 'color_3_wrist_right'):
            image, _ = self.converter._decode_image(self.colors[index][key], self.header.image_specs[key], key)
            images.append(rgb_uint8(image))
        return dict(self.vectors(index), head=images[0], wrist=images[1], task=self.header.task)


class DualMcapEpisode:
    """Read recorded model-frame vectors without loading a robot or a converter."""

    def __init__(self, path, task=None):
        from mcap.reader import make_reader
        self.path, self.records, self.colors = path, [], []
        metadata = None
        first_stamp, previous_stamp = None, None
        with path.open('rb') as stream:
            for _, channel, message in make_reader(stream).iter_messages(
                    topics=['/episode/meta', '/whole_body/frame']):
                if channel.message_encoding.lower() != 'json':
                    raise ValueError(f'{path}: expected JSON on {channel.topic}')
                payload = json.loads(message.data)
                if channel.topic == '/episode/meta':
                    if metadata is not None:
                        raise ValueError(f'{path}: duplicate episode metadata')
                    metadata = payload
                    config, info = payload['config'], payload['info']
                    if info.get('format') != 'r1arm_dual_real_mcap_json_v2':
                        raise ValueError(f'{path}: unsupported dual MCAP format')
                    if config.get('dual_arm') is not True or any(config.get(key) != 16 for key in ('state_dim', 'action_dim')):
                        raise ValueError(f'{path}: expected 16-D dual-arm recording')
                    if tuple(config.get('joint_names', ())) != wire.DUAL_JOINT_NAMES:
                        raise ValueError(f'{path}: joint order differs from right-first dual layout')
                    if tuple(info.get('camera_order', ())) != tuple(DUAL_CAMERAS.values()):
                        raise ValueError(f'{path}: unexpected camera order')
                    self.fps = float(info['frequency_hz'])
                    if not np.isfinite(self.fps) or self.fps <= 0:
                        raise ValueError(f'{path}: invalid recording FPS')
                    self.task = (task or payload.get('text', {}).get('goal', '')).strip()
                    if not self.task:
                        raise ValueError('Dataset task is empty; provide the training prompt with --task')
                    continue
                if metadata is None:
                    raise ValueError(f'{path}: frame precedes episode metadata')
                index, stamp = payload.get('idx'), payload.get('sample_time_ns')
                if index != len(self.records):
                    raise ValueError(f'{path}: non-contiguous frame index {index}')
                if not isinstance(stamp, int) or stamp != message.log_time or (previous_stamp is not None and stamp <= previous_stamp):
                    raise ValueError(f'{path}: invalid/non-monotonic sample timestamps')
                first_stamp = stamp if first_stamp is None else first_stamp
                previous_stamp = stamp
                state = self._vector(payload['states'], 'joint_state', 'hand_state', 'robot_q_current')
                action = self._vector(payload['actions'], 'action', 'hand_cmd', 'robot_q_desired')
                colors = payload['colors']
                if set(colors) != set(DUAL_CAMERAS.values()):
                    raise ValueError(f'{path}: missing or unexpected camera stream at frame {index}')
                self.records.append(dict(state=state, action=action, frame_index=index, timestamp=index / self.fps,
                                         source_timestamp=(stamp - first_stamp) / 1e9, episode_index=0,
                                         record_segment=payload.get('record_segment', 0)))
                self.colors.append(colors)
        if not self.records:
            raise ValueError(f'{path}: no recorded frames')

    @staticmethod
    def _vector(group, full_key, grip_key, alias):
        full = vector8(group[full_key], full_key, 16)
        arms = vector8(group['arms'], 'arms', 14)
        grips = vector8(group[grip_key], grip_key, 2)
        assembled = np.r_[arms[:7], grips[:1], arms[7:], grips[1:]]
        if not np.allclose(full, assembled, rtol=0, atol=1e-6):
            raise ValueError(f'{full_key}: flat vector disagrees with arms/grippers')
        if not np.allclose(full, vector8(group[alias], alias, 16), rtol=0, atol=1e-6):
            raise ValueError(f'{alias} disagrees with the flat vector')
        return full

    def __len__(self):
        return len(self.records)

    def vectors(self, index):
        return self.records[index]

    def frame(self, index):
        from PIL import Image
        frame = dict(self.vectors(index), task=self.task)
        for role, key in DUAL_CAMERAS.items():
            record = self.colors[index][key]
            if record.get('encoding', '').lower() not in ('jpeg', 'jpg', 'png'):
                raise ValueError(f'{key}: unsupported image encoding')
            if tuple(record.get(field) for field in ('height', 'width', 'channels')) != (480, 640, 3):
                raise ValueError(f'{key}: expected declared image shape (480, 640, 3)')
            raw = base64.b64decode(record['data'], validate=True)
            with Image.open(io.BytesIO(raw)) as image:
                frame[role] = rgb_uint8(np.asarray(image.convert('RGB')))
        return frame


def open_episode(args):
    root = args.dataset_root.expanduser().resolve()
    arm_mode = getattr(args, 'arm_mode', 'single')
    reader = DualMcapEpisode if arm_mode == 'dual' else McapEpisode
    if (root / 'meta/info.json').is_file():
        return LeRobotEpisode(root, args.repo_id, args.episode, args.task, args.video_backend, arm_mode)
    if root.is_file() and root.suffix.lower() == '.mcap':
        return reader(root, args.task)
    files = sorted(root.glob('*.mcap')) if root.is_dir() else []
    if files:
        if args.episode >= len(files):
            raise ValueError(f'MCAP episode ordinal {args.episode} out of range, directory contains {len(files)} files')
        return reader(files[args.episode], args.task)
    raise FileNotFoundError(f'{root}: expected a LeRobot root, MCAP file or directory of MCAP files')


def first_closed(values, indices, threshold, hold_frames):
    """First sustained closed sample; gaps cannot count as consecutive frames."""
    closed = np.asarray(values) < threshold
    indices = np.asarray(indices)
    for i in range(max(0, len(closed) - hold_frames + 1)):
        if closed[i:i + hold_frames].all() and np.all(np.diff(indices[i:i + hold_frames]) == 1):
            return int(i)
    return None


def closure_comparison(pred, gt, indices, fps, threshold, hold_frames, gripper_index=7):
    p = first_closed(pred[:, gripper_index], indices, threshold, hold_frames)
    g = first_closed(gt[:, gripper_index], indices, threshold, hold_frames)
    return dict(pred_first_closed_frame=int(indices[p]) if p is not None else None,
                gt_first_closed_frame=int(indices[g]) if g is not None else None,
                closure_error_frames=int(indices[p] - indices[g]) if p is not None and g is not None else None,
                closure_error_seconds=float((indices[p] - indices[g]) / fps) if p is not None and g is not None else None,
                prediction_initially_closed=bool(pred[0, gripper_index] < threshold),
                gt_initially_closed=bool(gt[0, gripper_index] < threshold))


def save_preview(frame, path):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [frame['head']]
    if 'wrist_left' in frame:
        images.append(frame['wrist_left'])
    images.append(frame['wrist'])
    Image.fromarray(np.concatenate(images, axis=1)).save(path)


def evaluate(episode, connection, args, output):
    arm_mode = getattr(args, 'arm_mode', 'single')
    _, joint_names, _, dimension = wire.contract_spec(arm_mode)
    arm_indices = np.r_[0:7, 8:15] if arm_mode == 'dual' else np.arange(7)
    grip_indices = (7, 15) if arm_mode == 'dual' else (7,)
    end = min(len(episode), args.start_frame + args.max_frames) if args.max_frames else len(episode)
    if args.start_frame >= end:
        raise ValueError('--start-frame leaves no frames to evaluate')
    keep = 1 if args.mode == 'step' else args.execute_chunk_steps
    stride = args.stride if args.stride is not None else keep
    if args.mode == 'chunk' and stride < keep:
        raise ValueError('Chunk --stride must be >= --execute-chunk-steps to avoid double-counting overlapping predictions')
    predictions, ground_truth, states, indices, timestamps, anchors, offsets = [], [], [], [], [], [], []
    chunks, chunk_gt, valid_lengths, chunk_anchors, window_rows = [], [], [], [], []
    for count, anchor in enumerate(range(args.start_frame, end, stride)):
        frame = episode.frame(anchor)
        if count == 0 or args.save_inputs:
            save_preview(frame, output / ('preview.png' if count == 0 else f'inputs/frame_{frame["frame_index"]:06d}.jpg'))
        started = time.monotonic()
        result = connection.infer(wire.observation(frame['state'], frame['head'], frame['wrist'], frame['task'],
                                                   arm_mode=arm_mode, wrist_left=frame.get('wrist_left')))
        raw = wire.absolute_actions(result, arm_mode)
        seconds = time.monotonic() - started
        valid = min(wire.HORIZON, end - anchor)
        actual = [episode.vectors(anchor + j) for j in range(valid)]
        gt_window = np.stack([step['action'] for step in actual])
        window_indices = np.array([step['frame_index'] for step in actual])
        diagnostics = {}
        for side, grip_index in zip(('right', 'left'), grip_indices):
            prefix = f'{side}_' if arm_mode == 'dual' else ''
            diagnostics.update({prefix + key: value for key, value in closure_comparison(
                raw[:valid], gt_window, window_indices, episode.fps,
                args.gripper_close_threshold, args.close_hold_frames, grip_index).items()})
        window_rows.append(dict(anchor_frame=frame['frame_index'], valid_steps=valid, inference_seconds=seconds,
                                arm_mae_rad=float(np.abs(raw[:valid, arm_indices] - gt_window[:, arm_indices]).mean()),
                                gripper_mae=float(np.abs(raw[:valid, grip_indices] - gt_window[:, grip_indices]).mean()),
                                **diagnostics))
        padded_gt = np.full((wire.HORIZON, dimension), np.nan)
        padded_gt[:valid] = gt_window
        chunks.append(raw)
        chunk_gt.append(padded_gt)
        valid_lengths.append(valid)
        chunk_anchors.append(frame['frame_index'])
        for j, step in enumerate(actual[:min(keep, valid)]):
            predictions.append(raw[j])
            ground_truth.append(step['action'])
            states.append(step['state'])
            indices.append(step['frame_index'])
            timestamps.append(step['timestamp'])
            anchors.append(frame['frame_index'])
            offsets.append(j)
        close_errors = {key: value for key, value in diagnostics.items() if key.endswith('closure_error_frames')}
        print(f'[dataset] infer={count} frame={frame["frame_index"]} keep={min(keep, valid)} '
              f'arm_MAE={window_rows[-1]["arm_mae_rad"]:.5f} rad '
              f'grip_MAE={window_rows[-1]["gripper_mae"]:.5f} '
              f'close_error_frames={close_errors}', flush=True)
    pred, gt, state = np.stack(predictions), np.stack(ground_truth), np.stack(states)
    index, timestamps = np.asarray(indices), np.asarray(timestamps)
    error = np.abs(pred - gt)
    closure = {}
    for side, grip_index in zip(('right', 'left'), grip_indices):
        prefix = f'{side}_' if arm_mode == 'dual' else ''
        closure.update({prefix + key: value for key, value in closure_comparison(
            pred, gt, index, episode.fps, args.gripper_close_threshold,
            args.close_hold_frames, grip_index).items()})
    summary = dict(source=str(episode.path), episode=args.episode, mode=args.mode, arm_mode=arm_mode, fps=episode.fps,
                   frames=len(pred), inferences=len(chunks), stride=stride, execute_steps=keep,
                   action_space='absolute_model', metric_source='raw_server_actions_without_clipping',
                   arm_mae_rad=float(error[:, arm_indices].mean()),
                   gripper_mae=float(error[:, grip_indices].mean()),
                   per_joint_mae=error.mean(0).tolist(), joint_names=list(joint_names),
                   gripper_close_threshold=args.gripper_close_threshold, close_hold_frames=args.close_hold_frames,
                   closure_note='Negative closure error means prediction closed earlier; initially-closed sequences do not establish a new closing event.',
                   **closure)
    if arm_mode == 'dual':
        summary.update(right_arm_mae_rad=float(error[:, :7].mean()),
                       left_arm_mae_rad=float(error[:, 8:15].mean()),
                       right_gripper_mae=float(error[:, 7].mean()),
                       left_gripper_mae=float(error[:, 15].mean()))
    np.savez_compressed(output / 'predictions.npz', pred=pred, gt=gt, states=state, frame_indices=index,
                        timestamps=timestamps, anchor_frames=np.asarray(anchors), chunk_steps=np.asarray(offsets),
                        chunks=np.stack(chunks), chunk_gt=np.stack(chunk_gt), chunk_valid_lengths=valid_lengths,
                        chunk_anchor_frames=chunk_anchors)
    with (output / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['frame_index', 'timestamp', 'anchor_frame', 'chunk_step'] +
                        [prefix + name for prefix in ('pred_', 'gt_', 'state_') for name in joint_names])
        for i in range(len(pred)):
            writer.writerow([index[i], timestamps[i], anchors[i], offsets[i], *pred[i], *gt[i], *state[i]])
    with (output / 'windows.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(window_rows[0]))
        writer.writeheader()
        writer.writerows(window_rows)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    if not args.no_plot:
        save_plots(pred, gt, state, timestamps, args, output)
    return summary


def save_plots(pred, gt, state, timestamps, args, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = timestamps - timestamps[0]
    arm_mode = getattr(args, 'arm_mode', 'single')
    _, joint_names, _, dimension = wire.contract_spec(arm_mode)
    fig, axes = plt.subplots(dimension // 2, 2, figsize=(15, 12 if dimension == 8 else 22), sharex=True, layout='constrained')
    for j, ax in enumerate(axes.flat):
        ax.plot(t, state[:, j], color='0.6', linewidth=1., label='Recorded state')
        ax.plot(t, gt[:, j], linewidth=1.3, label='GT absolute action')
        ax.plot(t, pred[:, j], '--', linewidth=1.2, label='Pi0.5 raw prediction')
        ax.set_title(joint_names[j])
        ax.set_ylabel('Gripper model units' if j in (7, 15) else 'rad')
        ax.grid(alpha=.25)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]: ax.set_xlabel('Recorded time (s)')
    fig.suptitle(f'R1Arm Pi0.5 dataset inference ({args.mode}); predictions use recorded observations')
    fig.savefig(output / 'joints.png', dpi=150)
    plt.close(fig)
    grippers = (7, 15) if arm_mode == 'dual' else (7,)
    fig, axes = plt.subplots(len(grippers), 1, figsize=(13, 4 * len(grippers)), layout='constrained')
    for grip_index, ax in zip(grippers, np.atleast_1d(axes)):
        ax.plot(t, state[:, grip_index], color='0.6', label='Recorded gripper state')
        ax.plot(t, gt[:, grip_index], label='GT gripper target')
        ax.plot(t, pred[:, grip_index], '--', label='Pi0.5 gripper target')
        ax.axhline(args.gripper_close_threshold, color='black', linestyle=':', label='Closed threshold')
        ax.set(xlabel='Recorded time (s)', ylabel='Gripper model units',
               title=f'{joint_names[grip_index]}: smaller values mean more closed')
        ax.grid(alpha=.25)
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.18), ncol=4, fontsize=9)
    fig.savefig(output / 'gripper.png', dpi=160)
    plt.close(fig)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm-mode', choices=('single', 'dual'), default='single')
    parser.add_argument('--checkpoint', type=Path, default=WORKSPACE / 'ckpts/Pi0.5_r1arm_Tube_classification')
    parser.add_argument('--asset-id', default=os.environ.get('R1ARM_LEROBOT_REPO', 'local/tube_classification'))
    parser.add_argument('--dataset-root', '--input', dest='dataset_root', type=Path, required=True,
                        help='LeRobot root, original MCAP file or directory of MCAP files')
    parser.add_argument('--repo-id', default='local/tube_classification')
    parser.add_argument('--episode', type=int, default=0, help='LeRobot episode ID, or zero-based ordinal in a sorted MCAP directory')
    parser.add_argument('--task', '--prompt', help='Override dataset prompt; MCAP without task text defaults to the known training prompt')
    parser.add_argument('--video-backend', choices=('pyav', 'torchcodec'), default='pyav')
    parser.add_argument('--mode', choices=('step', 'chunk'), default='step')
    parser.add_argument('--execution', choices=('offline', 'observe', 'execute'), default='offline',
                        help='offline: metrics only; observe: hardware hold plus inference; execute: send policy targets')
    parser.add_argument('--execute', dest='execution', action='store_const', const='execute',
                        help='Alias for --execution execute')
    parser.add_argument('--dataset-state-source', choices=('dataset', 'live'), default='dataset',
                        help='Hardware runs: recorded or measured state; dual-arm hardware requires live')
    parser.add_argument('--execute-chunk-steps', type=int, default=50)
    parser.add_argument('--stride', type=int, help='Default: 1 for step; execute-chunk-steps for chunk')
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--duration', type=float, default=0., help='Hardware run time limit in seconds; 0 = unlimited')
    parser.add_argument('--policy-host', default='127.0.0.1')
    parser.add_argument('--policy-port', type=int, default=8000)
    parser.add_argument('--openpi-client-src', type=Path, default=CLIENT_SRC)
    parser.add_argument('--connect-timeout', type=float, default=10.)
    parser.add_argument('--request-timeout', type=float, default=30.)
    parser.add_argument('--gripper-close-threshold', type=float, default=0.)
    parser.add_argument('--close-hold-frames', type=int, default=3)
    parser.add_argument('--save-inputs', action='store_true')
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    add_hardware_arguments(parser)
    return parser


def run_hardware(args):
    # Import only for an explicitly selected hardware run. Reuse deployment's
    # action queue, physical clipping, serial/DDS controller and cleanup.
    if __package__:
        from . import eval_r1_arm_pi05 as deployment
    else:
        import eval_r1_arm_pi05 as deployment
    if args.stride not in (None, 1 if args.mode == 'step' else args.execute_chunk_steps):
        raise ValueError('Hardware playback requires contiguous frames; omit --stride')
    if args.save_inputs or args.no_plot:
        raise ValueError('--save-inputs/--no-plot apply to offline metrics only')
    # Inherit new live-runner options without weakening its validation.
    options = argparse.Namespace(**(vars(deployment.build_parser().parse_args([])) | vars(args)))
    options.arm_mode = args.arm_mode
    options.mode = args.execution
    options.observation_source = 'dataset'
    options.execute_chunk_steps = 1 if args.mode == 'step' else args.execute_chunk_steps
    # None preserves each frame's dataset task instead of overriding it with
    # the live runner's default training prompt.
    deployment.validate_args(argparse.Namespace(**(vars(options) | {'task': args.task or wire.PROMPT})))
    episode = open_episode(options)
    if not np.isfinite(episode.fps) or episode.fps <= 0:
        raise ValueError('Dataset FPS must be positive and finite')
    if args.start_frame >= len(episode):
        raise ValueError('--start-frame is beyond the selected dataset episode')
    first = episode.frame(args.start_frame)
    # Validate input and prompt before opening hardware or enabling motors.
    wire.observation(first['state'], first['head'], first['wrist'], first['task'],
                     arm_mode=options.arm_mode, wrist_left=first.get('wrist_left'))
    if args.output_dir is not None:
        options.log_dir = args.output_dir
    config_path = options.teleop_root.expanduser().resolve() / 'robot/r1arm_config.py'
    arm_config = deployment.hw._load_file_module('_pi05_dataset_arm_config', config_path)
    policy = deployment.R1ArmPi05(options, arm_config)
    try:
        if options.dataset_state_source == 'dataset':
            policy.check_state(first['state'])
        recorder = contextlib.nullcontext(None) if options.no_save_log else deployment.hw.RunLog(
            options.log_dir,
            metadata={'args': vars(options), 'runner': 'Pi0.5 dataset hardware',
                      'joint_names': wire.contract_spec(options.arm_mode)[1]},
            rerun=options.rerun or options.rerun_save, rerun_spawn=options.rerun,
        )
        print(f'[dataset] execution={options.mode}; inference={args.mode}; '
              f'state_source={options.dataset_state_source}; GT actions are logging-only', flush=True)
        if not np.isclose(options.frequency, episode.fps):
            print(f'[timing] dataset={episode.fps:g} FPS; playback={options.frequency:g} Hz', flush=True)
        with recorder as log:
            deployment.deploy(options, policy, log, source=episode)
    finally:
        policy.close()


def run(args):
    for name in ('episode', 'start_frame', 'max_frames'):
        if getattr(args, name) < 0: raise ValueError(f'--{name.replace("_", "-")} must be nonnegative')
    if not 1 <= args.execute_chunk_steps <= 50 or (args.stride is not None and args.stride <= 0):
        raise ValueError('Execution steps must be 1..50; stride must be positive')
    if args.close_hold_frames <= 0 or not np.isfinite(args.gripper_close_threshold):
        raise ValueError('Closing threshold must be finite and hold frames positive')
    for name in ('connect_timeout', 'request_timeout'):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0: raise ValueError(f'{name} must be positive and finite')
    if not 0 < args.policy_port < 65536: raise ValueError('Invalid policy port')
    if args.arm_mode == 'dual' and args.execution != 'offline' and args.dataset_state_source != 'live':
        raise ValueError('Dual-arm dataset hardware requires --dataset-state-source live')
    if args.execution != 'offline':
        return run_hardware(args)
    if args.dataset_state_source != 'dataset':
        raise ValueError('Live robot state requires --execution observe or execute')
    episode = open_episode(args)
    if not np.isfinite(episode.fps) or episode.fps <= 0: raise ValueError('Dataset FPS must be positive and finite')
    output = args.output_dir or WORKSPACE / 'unitree_lerobot/logs/r1arm_pi05_dataset' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint, stats, contract = wire.load_contract(args.checkpoint, args.asset_id, args.arm_mode)
    print(f'[source] {episode.path}; frames={len(episode)}; fps={episode.fps:g}', flush=True)
    print(f'[output] {output}', flush=True)
    connection = OpenPIConnection(args)
    try:
        wire.validate_server_metadata(connection.metadata, contract)
        summary = evaluate(episode, connection, args, output)
        (output / 'run.json').write_text(json.dumps(dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                                       checkpoint=str(checkpoint), r1arm_contract=contract,
                                                       server_metadata=connection.metadata), indent=2, ensure_ascii=False))
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        print('OFFLINE COMPLETE: dataset inference only; no robot/camera/serial/DDS opened', flush=True)
        return output, summary
    finally:
        connection.close()


if __name__ == '__main__':
    run(build_parser().parse_args())
