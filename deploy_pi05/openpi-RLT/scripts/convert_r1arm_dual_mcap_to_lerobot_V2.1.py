#!/usr/bin/env python3
# ruff: noqa: N999 -- Retain the user-facing v2.1 script filename.
"""Convert R1Arm dual-arm JSON v2 MCAP to LeRobot v2.1.

Based on convert_r1arm_mcap_to_lerobot_V2.1.py. Each /whole_body/frame
becomes one 30 Hz (metadata FPS) sample; the separate 90 Hz controller topic
is deliberately not mixed into the image-aligned training sequence.

State and absolute actions retain the recorded 16-D order:
[right J1..J7, right gripper, left J1..J7, left gripper].
All three RGB cameras are preserved at their recorded resolution.
Use pi05_r1arm_dual or pi05_r1arm_dual_lora for training, with fresh normalization
statistics. The pi05_r1arm configs remain for the original single-arm data.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
import hashlib
import io
import json
import logging
import math
from pathlib import Path
import shutil
import sys
from typing import Any
import uuid

from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.common.datasets.video_utils import encode_video_frames
from mcap.exceptions import EndOfFile
from mcap.reader import NonSeekingReader
import numpy as np
from PIL import Image

LOGGER = logging.getLogger("r1arm_dual_mcap_to_lerobot")

META_TOPIC = "/episode/meta"
FRAME_TOPIC = "/whole_body/frame"
EXPECTED_FORMAT = "r1arm_dual_real_mcap_json_v2"
EXPECTED_JOINT_NAMES = (
    "J1",
    "J2",
    "J3",
    "J4",
    "J5",
    "J6",
    "J7",
    "dex1_gripper_joint",
    *(f"left_J{i}" for i in range(1, 8)),
    "left_dex1_gripper_joint",
)
CAMERA_FEATURES = {
    "color_0_head_left": "observation.images.head_left",
    "color_2_wrist_left": "observation.images.wrist_left",
    "color_3_wrist_right": "observation.images.wrist_right",
}
STATE_KEY = "observation.state"
ACTION_KEY = "action"
STATE_DIM = 16
ACTION_DIM = 16
ARM_INDICES = (*range(7), *range(8, 15))
GRIPPER_INDICES = (7, 15)
DELTA_JOINT_MASK = (True,) * 7 + (False,) + (True,) * 7 + (False,)
OPENPI_CAMERA_MAPPING = {
    "observation.images.head_left": "base_0_rgb",
    "observation.images.wrist_left": "left_wrist_0_rgb",
    "observation.images.wrist_right": "right_wrist_0_rgb",
}
FPS_WARNING_TOLERANCE = 0.5
FPS_ERROR_TOLERANCE = 1.0
GRIPPER_OPEN_TARGET = 0.0245
IDLE_JOINT_RANGE_THRESHOLD = 0.02  # rad, maximum peak-to-peak range of any arm joint
IDLE_GRIPPER_OPEN_TOLERANCE = 0.001  # recorded Dex1 logical position units


class ConversionError(RuntimeError):
    """Raised when an MCAP violates the expected recording contract."""


class R1ArmLeRobotDataset(LeRobotDataset):
    """Use the selected codec with the pinned v2.1 episode encoder hook."""

    vcodec = "h264"

    def encode_episode_videos(self, episode_index: int) -> dict:
        video_paths = {}
        for key in self.meta.video_keys:
            video_path = self.root / self.meta.get_video_file_path(episode_index, key)
            video_paths[key] = str(video_path)
            image_dir = self._get_image_file_path(episode_index, key, 0).parent
            encode_video_frames(image_dir, video_path, self.fps, vcodec=self.vcodec, overwrite=True)
        return video_paths


@dataclass(frozen=True)
class ImageSpec:
    height: int
    width: int
    channels: int
    encoding: str


@dataclass(frozen=True)
class EpisodeHeader:
    path: Path
    task: str
    fps: int
    joint_names: tuple[str, ...]
    camera_keys: tuple[str, ...]
    image_specs: dict[str, ImageSpec]
    meta: dict[str, Any]
    recover_truncated: bool = False


@dataclass
class RunningVectorStats:
    dim: int
    count: int = 0
    minimum: np.ndarray = field(init=False)
    maximum: np.ndarray = field(init=False)
    total: np.ndarray = field(init=False)
    total_square: np.ndarray = field(init=False)
    max_abs_step: np.ndarray = field(init=False)
    previous: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.minimum = np.full(self.dim, np.inf, dtype=np.float64)
        self.maximum = np.full(self.dim, -np.inf, dtype=np.float64)
        self.total = np.zeros(self.dim, dtype=np.float64)
        self.total_square = np.zeros(self.dim, dtype=np.float64)
        self.max_abs_step = np.zeros(self.dim, dtype=np.float64)

    def update(self, value: np.ndarray) -> None:
        value64 = value.astype(np.float64, copy=False)
        self.minimum = np.minimum(self.minimum, value64)
        self.maximum = np.maximum(self.maximum, value64)
        self.total += value64
        self.total_square += value64 * value64
        if self.previous is not None:
            self.max_abs_step = np.maximum(self.max_abs_step, np.abs(value64 - self.previous))
        self.previous = value64.copy()
        self.count += 1

    @property
    def mean(self) -> np.ndarray:
        return self.total / max(self.count, 1)

    @property
    def std(self) -> np.ndarray:
        variance = self.total_square / max(self.count, 1) - self.mean**2
        return np.sqrt(np.maximum(variance, 0.0))


@dataclass
class EpisodeReport:
    path: Path
    frame_count: int
    duration_s: float
    measured_fps: float
    state_stats: RunningVectorStats
    action_stats: RunningVectorStats
    unique_images: dict[str, int]


def _load_json_message(channel: Any, message: Any, path: Path) -> dict[str, Any]:
    if channel.message_encoding.lower() != "json":
        raise ConversionError(f"{path}: topic {channel.topic!r} uses {channel.message_encoding!r}, expected JSON")
    try:
        value = json.loads(message.data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConversionError(f"{path}: invalid JSON on topic {channel.topic!r}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConversionError(f"{path}: topic {channel.topic!r} payload must be a JSON object")
    return value


def _iter_json_messages(
    path: Path, *, recover_truncated: bool = False
) -> Iterator[tuple[str, int, dict[str, Any]]]:
    count = 0
    try:
        with path.open("rb") as stream:
            # Read in recording order without depending on footer/index offsets or
            # buffering an entire long episode for timestamp sorting.
            reader = NonSeekingReader(stream, validate_crcs=True)
            for _schema, channel, message in reader.iter_messages(
                topics=[META_TOPIC, FRAME_TOPIC], log_time_order=False
            ):
                if channel.topic not in {META_TOPIC, FRAME_TOPIC}:
                    continue
                payload = _load_json_message(channel, message, path)
                count += 1
                yield channel.topic, message.log_time, payload
    except ConversionError:
        raise
    except EndOfFile as exc:
        if recover_truncated and count:
            LOGGER.warning(
                "%s: truncated MCAP; recovered %d complete messages; incomplete tail discarded. "
                "This episode may not contain the complete task.", path, count,
            )
            return
        raise ConversionError(
            f"{path}: truncated MCAP after {count} complete messages (unexpected EOF). "
            "Use --recover-truncated to keep the readable prefix, or --exclude-episodes to skip this file."
        ) from exc
    except Exception as exc:
        raise ConversionError(f"{path}: failed to read MCAP: {exc}") from exc


def _require_dict(container: dict[str, Any], key: str, context: str) -> dict[str, Any]:
    value = container.get(key)
    if not isinstance(value, dict):
        raise ConversionError(f"{context}: {key!r} must be an object")
    return value


def _require_vector(container: dict[str, Any], key: str, dim: int, context: str) -> np.ndarray:
    if key not in container:
        raise ConversionError(f"{context}: missing {key!r}")
    try:
        value = np.asarray(container[key], dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ConversionError(f"{context}: {key!r} is not a numeric vector") from exc
    if value.shape != (dim,):
        raise ConversionError(f"{context}: {key!r} has shape {value.shape}, expected {(dim,)}")
    if not np.isfinite(value).all():
        raise ConversionError(f"{context}: {key!r} contains NaN or Inf")
    return value


def _validate_flat_layout(
    group: dict[str, Any],
    full_key: str,
    arm_key: str,
    gripper_key: str,
    context: str,
) -> np.ndarray:
    full = _require_vector(group, full_key, STATE_DIM, context)
    arm = _require_vector(group, arm_key, 14, context)
    gripper = _require_vector(group, gripper_key, 2, context)
    # arms is [right 7, left 7], but the flat vector interleaves grippers.
    assembled = np.concatenate((arm[:7], gripper[:1], arm[7:], gripper[1:]))
    if not np.allclose(full, assembled, rtol=0.0, atol=1e-6):
        raise ConversionError(
            f"{context}: {full_key!r} does not match [right arm, right gripper, left arm, left gripper] from {arm_key!r}/{gripper_key!r}"
        )
    return full


def _decode_image(record: Any, spec: ImageSpec, context: str) -> tuple[np.ndarray, bytes]:
    if not isinstance(record, dict):
        raise ConversionError(f"{context}: image record must be an object")
    encoding = str(record.get("encoding", "")).lower()
    if encoding not in {"jpeg", "jpg", "png"}:
        raise ConversionError(f"{context}: unsupported image encoding {encoding!r}")
    declared = (
        int(record.get("height", -1)),
        int(record.get("width", -1)),
        int(record.get("channels", -1)),
    )
    expected = (spec.height, spec.width, spec.channels)
    if declared != expected:
        raise ConversionError(f"{context}: declared image shape {declared}, expected {expected}")
    data = record.get("data")
    if not isinstance(data, str) or not data:
        raise ConversionError(f"{context}: missing base64 image data")
    try:
        raw = base64.b64decode(data, validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise ConversionError(f"{context}: image decode failed: {exc}") from exc
    if array.shape != expected:
        raise ConversionError(f"{context}: decoded image shape {array.shape}, expected {expected}")
    return array, raw


def _read_header(path: Path, task_override: str | None, *, recover_truncated: bool = False) -> EpisodeHeader:
    meta: dict[str, Any] | None = None
    first_frame: dict[str, Any] | None = None
    meta_count = 0
    for topic, _log_time, payload in _iter_json_messages(path, recover_truncated=recover_truncated):
        if topic == META_TOPIC:
            meta_count += 1
            if meta is None:
                meta = payload
        elif first_frame is None:
            first_frame = payload
        if meta is not None and first_frame is not None:
            break

    if meta is None:
        raise ConversionError(f"{path}: missing {META_TOPIC}")
    if meta_count != 1:
        raise ConversionError(f"{path}: expected one {META_TOPIC} message, found {meta_count}")
    if first_frame is None:
        raise ConversionError(f"{path}: missing {FRAME_TOPIC} messages")

    info = _require_dict(meta, "info", str(path))
    config = _require_dict(meta, "config", str(path))
    text = meta.get("text", {})
    if text is not None and not isinstance(text, dict):
        raise ConversionError(f"{path}: meta.text must be an object")

    if info.get("format") != EXPECTED_FORMAT:
        raise ConversionError(f"{path}: info.format={info.get('format')!r}, expected {EXPECTED_FORMAT!r}")
    expected_config = {"dual_arm": True, "state_dim": STATE_DIM, "action_dim": ACTION_DIM}
    for key, expected_value in expected_config.items():
        if config.get(key) != expected_value:
            raise ConversionError(f"{path}: config.{key}={config.get(key)!r}, expected {expected_value!r}")

    joint_names = tuple(config.get("joint_names", ()))
    if joint_names != EXPECTED_JOINT_NAMES:
        raise ConversionError(f"{path}: joint_names={joint_names!r}, expected {EXPECTED_JOINT_NAMES!r}")
    # Dual v2 stores camera order in info, unlike the single-arm v1 config.
    camera_keys = tuple(info.get("camera_order", ()))
    if camera_keys != tuple(CAMERA_FEATURES):
        raise ConversionError(f"{path}: camera keys/order={camera_keys!r}, expected {tuple(CAMERA_FEATURES)!r}")

    frequency = float(info.get("frequency_hz", math.nan))
    fps = round(frequency) if math.isfinite(frequency) else 0
    if fps <= 0 or not math.isclose(frequency, fps, rel_tol=0.0, abs_tol=0.01):
        raise ConversionError(f"{path}: frequency_hz={frequency!r} is not a supported integer FPS")

    colors = _require_dict(first_frame, "colors", f"{path}: first frame")
    if set(colors) != set(camera_keys):
        raise ConversionError(f"{path}: first-frame camera keys/order={tuple(colors)!r}, expected {camera_keys!r}")
    image_specs: dict[str, ImageSpec] = {}
    for camera in camera_keys:
        record = _require_dict(colors, camera, f"{path}: first frame")
        spec = ImageSpec(
            height=int(record.get("height", -1)),
            width=int(record.get("width", -1)),
            channels=int(record.get("channels", -1)),
            encoding=str(record.get("encoding", "")).lower(),
        )
        if spec.height <= 0 or spec.width <= 0 or spec.channels != 3:
            raise ConversionError(f"{path}: invalid image spec for {camera}: {spec}")
        image_specs[camera] = spec

    task = str(task_override if task_override is not None else (text or {}).get("goal", "")).strip()
    if not task:
        raise ConversionError(f"{path}: task is empty; pass --task to provide one")
    return EpisodeHeader(path, task, fps, joint_names, camera_keys, image_specs, meta, recover_truncated)


def _assert_compatible(reference: EpisodeHeader, candidate: EpisodeHeader) -> None:
    fields = ("fps", "joint_names", "camera_keys", "image_specs")
    for name in fields:
        if getattr(reference, name) != getattr(candidate, name):
            raise ConversionError(f"{candidate.path}: {name} differs from first episode {reference.path}")


def _features(header: EpisodeHeader, storage: str) -> dict[str, dict[str, Any]]:
    image_dtype = "video" if storage == "video" else "image"
    features: dict[str, dict[str, Any]] = {
        STATE_KEY: {
            "dtype": "float32",
            "shape": (STATE_DIM,),
            "names": list(header.joint_names),
        },
        ACTION_KEY: {
            "dtype": "float32",
            "shape": (ACTION_DIM,),
            "names": list(header.joint_names),
        },
    }
    for raw_key, feature_key in CAMERA_FEATURES.items():
        spec = header.image_specs[raw_key]
        features[feature_key] = {
            "dtype": image_dtype,
            "shape": (spec.height, spec.width, spec.channels),
            "names": ["height", "width", "channel"],
        }
    return features


def _convert_episode(dataset: LeRobotDataset | None, header: EpisodeHeader) -> EpisodeReport:
    state_stats = RunningVectorStats(STATE_DIM)
    action_stats = RunningVectorStats(ACTION_DIM)
    image_hashes: dict[str, set[bytes]] = {key: set() for key in header.camera_keys}
    meta_messages = 0
    frame_count = 0
    first_sample_time: int | None = None
    previous_sample_time: int | None = None
    previous_idx: int | None = None

    for topic, log_time, payload in _iter_json_messages(header.path, recover_truncated=header.recover_truncated):
        if topic == META_TOPIC:
            meta_messages += 1
            continue

        context = f"{header.path}: frame {frame_count}"
        idx = payload.get("idx")
        if not isinstance(idx, int):
            raise ConversionError(f"{context}: idx must be an integer")
        if previous_idx is None and idx != 0:
            raise ConversionError(f"{context}: first idx is {idx}, expected 0")
        if previous_idx is not None and idx != previous_idx + 1:
            raise ConversionError(f"{context}: non-contiguous idx {previous_idx} -> {idx}")

        sample_time = payload.get("sample_time_ns")
        if not isinstance(sample_time, int):
            raise ConversionError(f"{context}: sample_time_ns must be an integer")
        if sample_time != log_time:
            raise ConversionError(f"{context}: sample_time_ns ({sample_time}) != MCAP log_time ({log_time})")
        if previous_sample_time is not None and sample_time <= previous_sample_time:
            raise ConversionError(f"{context}: sample_time_ns is not strictly increasing")
        if first_sample_time is None:
            first_sample_time = sample_time

        states = _require_dict(payload, "states", context)
        state = _validate_flat_layout(states, "joint_state", "arms", "hand_state", f"{context}.states")
        state_alias = _require_vector(states, "robot_q_current", STATE_DIM, f"{context}.states")
        if not np.allclose(state, state_alias, rtol=0.0, atol=1e-6):
            raise ConversionError(f"{context}: joint_state != robot_q_current")

        actions = _require_dict(payload, "actions", context)
        action = _validate_flat_layout(actions, "action", "arms", "hand_cmd", f"{context}.actions")
        action_alias = _require_vector(actions, "robot_q_desired", ACTION_DIM, f"{context}.actions")
        if not np.allclose(action, action_alias, rtol=0.0, atol=1e-6):
            raise ConversionError(f"{context}: action != robot_q_desired")

        colors = _require_dict(payload, "colors", context)
        if set(colors) != set(header.camera_keys):
            raise ConversionError(f"{context}: camera keys/order={tuple(colors)!r}, expected {header.camera_keys!r}")
        frame: dict[str, Any] = {
            STATE_KEY: state,
            ACTION_KEY: action,
            "task": header.task,
        }
        for raw_key in header.camera_keys:
            image, raw = _decode_image(colors.get(raw_key), header.image_specs[raw_key], f"{context}.{raw_key}")
            frame[CAMERA_FEATURES[raw_key]] = image
            image_hashes[raw_key].add(hashlib.sha1(raw).digest())

        # LeRobot uses a regular time grid.  Source timing is checked below; not
        # storing jittered timestamps avoids false chunk-alignment failures.
        if dataset is not None:
            dataset.add_frame(frame)
        state_stats.update(state)
        action_stats.update(action)
        previous_idx = idx
        previous_sample_time = sample_time
        frame_count += 1

    if meta_messages != 1:
        raise ConversionError(f"{header.path}: expected one {META_TOPIC} message, found {meta_messages}")
    if frame_count < 2 or first_sample_time is None or previous_sample_time is None:
        raise ConversionError(f"{header.path}: at least two frames are required")

    duration_s = (previous_sample_time - first_sample_time) / 1e9
    measured_fps = (frame_count - 1) / duration_s
    fps_error = abs(measured_fps - header.fps)
    if fps_error > FPS_ERROR_TOLERANCE:
        raise ConversionError(f"{header.path}: measured FPS {measured_fps:.3f} differs from metadata FPS {header.fps}")
    if fps_error > FPS_WARNING_TOLERANCE:
        LOGGER.warning(
            "%s: measured FPS %.3f differs from metadata FPS %d; LeRobot will use the metadata rate",
            header.path,
            measured_fps,
            header.fps,
        )

    if dataset is not None:
        dataset.save_episode()
    return EpisodeReport(
        path=header.path,
        frame_count=frame_count,
        duration_s=duration_s,
        measured_fps=measured_fps,
        state_stats=state_stats,
        action_stats=action_stats,
        unique_images={key: len(values) for key, values in image_hashes.items()},
    )


def _array_text(value: np.ndarray) -> str:
    return np.array2string(value, precision=5, separator=", ", suppress_small=False)


def _log_report(report: EpisodeReport) -> None:
    LOGGER.info(
        "%s: %d frames, %.3f s, %.3f Hz",
        report.path.name,
        report.frame_count,
        report.duration_s,
        report.measured_fps,
    )
    LOGGER.info("  state min=%s", _array_text(report.state_stats.minimum))
    LOGGER.info("  state max=%s", _array_text(report.state_stats.maximum))
    LOGGER.info("  state std=%s", _array_text(report.state_stats.std))
    LOGGER.info("  action min=%s", _array_text(report.action_stats.minimum))
    LOGGER.info("  action max=%s", _array_text(report.action_stats.maximum))
    LOGGER.info("  action std=%s", _array_text(report.action_stats.std))
    LOGGER.info("  action max abs step=%s", _array_text(report.action_stats.max_abs_step))
    for raw_key, unique in report.unique_images.items():
        duplicate = report.frame_count - unique
        ratio = duplicate / report.frame_count
        log = LOGGER.warning if ratio > 0.10 else LOGGER.info
        log(
            "  %s: %d/%d unique images (duplicate ratio %.1f%%)",
            raw_key,
            unique,
            report.frame_count,
            ratio * 100,
        )


def _write_conversion_manifest(
    root: Path,
    repo_id: str,
    headers: list[EpisodeHeader],
    reports: list[EpisodeReport],
    storage: str,
    summary: dict[str, Any],
) -> None:
    manifest = {
        "converter": Path(__file__).name,
        "lerobot_codebase_version": CODEBASE_VERSION,
        "repo_id": repo_id,
        "robot_type": "r1arm_a7_dex1_dual",
        "storage": storage,
        "source_format": EXPECTED_FORMAT,
        "state_key": STATE_KEY,
        "action_key": ACTION_KEY,
        "action_representation": "absolute_joint_position",
        "openpi_config": "pi05_r1arm_dual_lora",
        "openpi_camera_mapping": OPENPI_CAMERA_MAPPING,
        "openpi_delta_joint_mask": list(DELTA_JOINT_MASK),
        "joint_names": list(EXPECTED_JOINT_NAMES),
        "camera_mapping": CAMERA_FEATURES,
        "conversion_summary": summary,
        "episodes": [
            {
                "source": str(header.path.resolve()),
                "task": header.task,
                "frames": report.frame_count,
                "duration_s": report.duration_s,
                "measured_fps": report.measured_fps,
                "unique_images": report.unique_images,
            }
            for header, report in zip(headers, reports, strict=True)
        ],
    }
    path = root / "meta" / "mcap_conversion.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _post_validate(
    root: Path,
    repo_id: str,
    expected_frames: int,
    chunk_size: int,
    video_backend: str,
) -> None:
    metadata = LeRobotDatasetMetadata(repo_id=repo_id, root=root)
    if metadata.info["codebase_version"] != "v2.1":
        raise ConversionError("post-validation: expected LeRobot v2.1 metadata")
    required = {STATE_KEY, ACTION_KEY, *CAMERA_FEATURES.values()}
    missing = required.difference(metadata.features)
    if missing:
        raise ConversionError(f"post-validation: missing LeRobot features {sorted(missing)}")
    if metadata.total_frames != expected_frames:
        raise ConversionError(
            f"post-validation: metadata has {metadata.total_frames} frames, expected {expected_frames}"
        )
    if tuple(metadata.features[STATE_KEY]["shape"]) != (STATE_DIM,):
        raise ConversionError("post-validation: observation.state is not 16-D")
    if tuple(metadata.features[ACTION_KEY]["shape"]) != (ACTION_DIM,):
        raise ConversionError("post-validation: action is not 16-D")

    action_times = [i / metadata.fps for i in range(chunk_size)]
    delta_timestamps = {ACTION_KEY: action_times}
    dataset = LeRobotDataset(
        repo_id=repo_id,
        root=root,
        delta_timestamps=delta_timestamps,
        video_backend=video_backend,
    )
    sample_indices = sorted({0, len(dataset) // 2, len(dataset) - 1})
    for index in sample_indices:
        sample = dataset[index]
        state = np.asarray(sample[STATE_KEY])
        action = np.asarray(sample[ACTION_KEY])
        if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
            raise ConversionError(f"post-validation: sample {index} has invalid state shape/value {state.shape}")
        if action.shape != (chunk_size, ACTION_DIM) or not np.isfinite(action).all():
            raise ConversionError(f"post-validation: sample {index} has invalid action chunk {action.shape}")
        for feature_key in CAMERA_FEATURES.values():
            image = np.asarray(sample[feature_key])
            height, width, channels = metadata.features[feature_key]["shape"]
            expected_shape = (channels, height, width)
            if image.shape != expected_shape or not np.isfinite(image).all():
                raise ConversionError(
                    f"post-validation: sample {index} has invalid {feature_key} shape/value "
                    f"{image.shape}, expected {expected_shape}"
                )
    LOGGER.info(
        "LeRobot v2.1 check passed: state=(16,), action chunk=(%d, 16), cameras=3",
        chunk_size,
    )
    # Check the dual-arm delta layout, then exercise the registered training pipeline.
    from openpi import transforms

    for index in sample_indices:
        sample = dataset[index]
        state = np.asarray(sample[STATE_KEY]).copy()
        absolute = np.asarray(sample[ACTION_KEY]).copy()
        data = {"state": state, "actions": absolute.copy()}
        data = transforms.DeltaActions(DELTA_JOINT_MASK)(data)
        if not np.array_equal(data["actions"][..., GRIPPER_INDICES], absolute[..., GRIPPER_INDICES]):
            raise ConversionError("post-validation: dual-arm gripper targets changed during delta transform")
        data = transforms.AbsoluteActions(DELTA_JOINT_MASK)(data)
        if not np.allclose(data["actions"], absolute, rtol=1e-5, atol=1e-6):
            raise ConversionError("post-validation: dual-arm action delta round trip failed")
        data = transforms.PadStatesAndActions(32)(data)
        if data["state"].shape != (32,) or data["actions"].shape != (chunk_size, 32):
            raise ConversionError(f"post-validation: invalid padded state/action shapes at {index}")
        task = metadata.tasks[int(sample["task_index"])]
        if not task.strip():
            raise ConversionError(f"post-validation: empty task text at {index}")
    from openpi.training import config as training_config
    from openpi.training import data_loader

    config = training_config.get_config("pi05_r1arm_dual_lora")
    model = replace(config.model, action_horizon=chunk_size)
    factory = replace(config.data, repo_id=repo_id, root=str(root))
    data_config = factory.create(config.assets_dirs, model)
    prompted = data_loader.TransformedDataset(dataset, [transforms.PromptFromLeRobotTask(metadata.tasks)])
    transformed = data_loader.transform_dataset(prompted, data_config, skip_norm_stats=True)
    for index in sample_indices:
        sample = transformed[index]
        if sample["state"].shape != (32,) or sample["actions"].shape != (chunk_size, 32):
            raise ConversionError(f"post-validation: invalid pi0.5 state/action shapes at {index}")
        if not all(image.shape == (224, 224, 3) for image in sample["image"].values()):
            raise ConversionError(f"post-validation: invalid pi0.5 image shapes at {index}")
        if not all(sample["image_mask"].values()):
            raise ConversionError("post-validation: all three dual-arm camera masks must be True")
        if not sample["tokenized_prompt_mask"].any():
            raise ConversionError("post-validation: empty task prompt after tokenization")
    LOGGER.info("pi0.5 dual-arm input check passed; compute normalization statistics before training")


def _discover_mcap_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() != ".mcap":
            raise ConversionError(f"input file must end with .mcap: {input_path}")
        return [input_path]
    if not input_path.is_dir():
        raise ConversionError(f"input path does not exist: {input_path}")
    files = sorted(path for path in input_path.rglob("*.mcap") if path.is_file())
    if not files:
        raise ConversionError(f"no .mcap files found under {input_path}")
    return files


def _inspect_idle_episode(
    path: Path, joint_threshold: float, gripper_tolerance: float, *, recover_truncated: bool = False
) -> dict[str, Any]:
    """Filter only confidently identified idle demos; unknown modes are retained.

    Use whole-episode peak-to-peak action ranges, not adjacent-frame changes:
    a slow, smooth demonstration must not be mistaken for a static recording.
    """
    modes: Counter[str] = Counter()
    stats = RunningVectorStats(ACTION_DIM)
    max_gripper_open_error = 0.0
    for topic, _log_time, payload in _iter_json_messages(path, recover_truncated=recover_truncated):
        if topic != FRAME_TOPIC:
            continue
        context = f"{path}: frame {stats.count}.actions"
        actions = _require_dict(payload, "actions", context)
        action = _validate_flat_layout(actions, "action", "arms", "hand_cmd", context)
        alias = _require_vector(actions, "robot_q_desired", ACTION_DIM, context)
        if not np.allclose(action, alias, rtol=0.0, atol=1e-6):
            raise ConversionError(f"{context}: action != robot_q_desired")
        mode = actions.get("control_mode")
        modes[mode if isinstance(mode, str) and mode else "missing_or_unknown"] += 1
        stats.update(action)
        max_gripper_open_error = max(
            max_gripper_open_error, float(np.max(np.abs(action[list(GRIPPER_INDICES)] - GRIPPER_OPEN_TARGET)))
        )
    if stats.count < 2:
        raise ConversionError(f"{path}: at least two frames are required")
    arm_ranges = stats.maximum[list(ARM_INDICES)] - stats.minimum[list(ARM_INDICES)]
    filtered = (
        set(modes).issubset({"hold", "home_reset"})
        and max_gripper_open_error <= gripper_tolerance
        and float(arm_ranges.max()) <= joint_threshold
    )
    return {
        "source": str(path.resolve()),
        "frames": stats.count,
        "control_modes": dict(modes),
        "arm_action_ranges_rad": arm_ranges.tolist(),
        "max_gripper_open_error": max_gripper_open_error,
        "filtered": filtered,
        "reason": "no tracking; only hold/home_reset; both grippers always open; small action ranges across both arms"
        if filtered
        else None,
    }


def _log_conversion_summary(summary: dict[str, Any], *, validate_only: bool = False) -> None:
    LOGGER.info(
        "%s汇总 | 输入=%d 条 | 手动排除=%d 条 | 自动过滤=%d 条 | 保留=%d 条 | 转换成功=%d 条",
        "校验" if validate_only else "转换",
        summary["input_episode_count"],
        summary["manually_excluded_episode_count"],
        summary["auto_filtered_episode_count"],
        summary["kept_episode_count"],
        summary["converted_episode_count"],
    )
    LOGGER.info(
        "  %s帧数=%d | LeRobot=%s | FPS=%s",
        "校验" if validate_only else "输出",
        summary["total_frames"],
        CODEBASE_VERSION,
        summary.get("fps"),
    )


def convert(args: argparse.Namespace) -> Path | None:
    if CODEBASE_VERSION != "v2.1":
        raise ConversionError(
            f"This converter requires the project's LeRobot v2.1 environment; got {CODEBASE_VERSION}. "
            "Source /sh/mjn/openpi-env/activate.sh first."
        )
    recover_truncated = getattr(args, "recover_truncated", False)
    mcap_files = _discover_mcap_files(args.input)
    input_count = len(mcap_files)
    LOGGER.info("Found %d MCAP episode(s)", len(mcap_files))
    excluded_names = set(args.exclude_episodes)
    unknown_names = excluded_names.difference(path.name for path in mcap_files)
    if unknown_names:
        raise ConversionError(f"excluded episode filenames not found: {sorted(unknown_names)}")
    manually_excluded = [str(path.resolve()) for path in mcap_files if path.name in excluded_names]
    if excluded_names:
        mcap_files = [path for path in mcap_files if path.name not in excluded_names]
        LOGGER.info("Excluded %d filename(s): %s", len(excluded_names), sorted(excluded_names))
        LOGGER.info("Using %d MCAP episode(s)", len(mcap_files))
    filter_idle = getattr(args, "filter_idle_episodes", True)
    joint_threshold = getattr(args, "idle_joint_range_threshold", IDLE_JOINT_RANGE_THRESHOLD)
    gripper_tolerance = getattr(args, "idle_gripper_open_tolerance", IDLE_GRIPPER_OPEN_TOLERANCE)
    if not math.isfinite(joint_threshold) or joint_threshold < 0:
        raise ConversionError("--idle-joint-range-threshold must be finite and >= 0")
    if not math.isfinite(gripper_tolerance) or gripper_tolerance < 0:
        raise ConversionError("--idle-gripper-open-tolerance must be finite and >= 0")
    auto_filtered: list[dict[str, Any]] = []
    if filter_idle:
        retained = []
        LOGGER.info(
            "Idle filtering enabled: arm peak-to-peak <= %.5f rad, gripper target %.5f +/- %.5f",
            joint_threshold,
            GRIPPER_OPEN_TARGET,
            gripper_tolerance,
        )
        for path in mcap_files:
            inspection = _inspect_idle_episode(
                path, joint_threshold, gripper_tolerance, recover_truncated=recover_truncated
            )
            if inspection["filtered"]:
                auto_filtered.append(inspection)
                LOGGER.warning(
                    "自动过滤 %s: %s; frames=%d, modes=%s, max arm range=%.6f rad, gripper error=%.6f",
                    path.name,
                    inspection["reason"],
                    inspection["frames"],
                    inspection["control_modes"],
                    max(inspection["arm_action_ranges_rad"]),
                    inspection["max_gripper_open_error"],
                )
            else:
                retained.append(path)
                if "missing_or_unknown" in inspection["control_modes"]:
                    LOGGER.warning("%s: control_mode missing/unknown; retained without idle classification", path)
        mcap_files = retained
    summary = {
        "recover_truncated": recover_truncated,
        "input_episode_count": input_count,
        "manually_excluded_episode_count": len(manually_excluded),
        "auto_filtered_episode_count": len(auto_filtered),
        "kept_episode_count": len(mcap_files),
        "converted_episode_count": 0,
        "total_frames": 0,
        "manually_excluded_sources": manually_excluded,
        "auto_filtered_episodes": auto_filtered,
        "idle_filter": {
            "enabled": filter_idle,
            "joint_range_threshold_rad": joint_threshold,
            "gripper_open_target": GRIPPER_OPEN_TARGET,
            "gripper_open_tolerance": gripper_tolerance,
        },
    }
    if not mcap_files:
        _log_conversion_summary(summary, validate_only=args.validate_only)
        if args.validate_only:
            return None
        raise ConversionError("all episodes were excluded or filtered; no dataset was written")
    headers = [_read_header(path, args.task, recover_truncated=recover_truncated) for path in mcap_files]
    reference = headers[0]
    summary["fps"] = reference.fps
    for header in headers[1:]:
        _assert_compatible(reference, header)

    if args.validate_only:
        for episode_index, header in enumerate(headers):
            LOGGER.info("Validating episode %d/%d: %s", episode_index + 1, len(headers), header.path)
            report = _convert_episode(None, header)
            summary["total_frames"] += report.frame_count
            _log_report(report)
        LOGGER.info("Full MCAP validation passed for %d episode(s)", len(headers))
        _log_conversion_summary(summary, validate_only=True)
        return None

    if args.output_dir is None:
        raise ConversionError("--output-dir is required unless --validate-only is used")
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise ConversionError(
            f"output already exists: {output_dir}. Choose a new path; this tool never overwrites datasets."
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.parent / f".{output_dir.name}.incomplete-{uuid.uuid4().hex}"
    reports: list[EpisodeReport] = []
    dataset = None
    try:
        dataset = R1ArmLeRobotDataset.create(
            repo_id=args.repo_id,
            root=staging,
            fps=reference.fps,
            robot_type="r1arm_a7_dex1_dual",
            features=_features(reference, args.storage),
            use_videos=args.storage == "video",
            image_writer_threads=args.image_writer_threads,
            video_backend=args.video_backend,
        )
        dataset.vcodec = "h264" if args.vcodec == "auto" else args.vcodec
        for episode_index, header in enumerate(headers):
            LOGGER.info("Converting episode %d/%d: %s", episode_index + 1, len(headers), header.path)
            report = _convert_episode(dataset, header)
            reports.append(report)
            _log_report(report)
        dataset.stop_image_writer()
        summary["converted_episode_count"] = len(reports)
        summary["total_frames"] = sum(report.frame_count for report in reports)
        _write_conversion_manifest(staging, args.repo_id, headers, reports, args.storage, summary)
        if not args.skip_post_validation:
            _post_validate(
                staging,
                args.repo_id,
                expected_frames=sum(report.frame_count for report in reports),
                chunk_size=args.chunk_size,
                video_backend=args.video_backend,
            )
        staging.rename(output_dir)
    except BaseException:
        try:
            if dataset is not None:
                dataset.stop_image_writer()
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        raise

    LOGGER.info("LeRobot v2.1 dataset written to %s", output_dir)
    LOGGER.info(
        "Dataset repo_id=%s, root=%s; use pi05_r1arm_dual_lora or pi05_r1arm_dual with fresh normalization statistics",
        args.repo_id,
        output_dir,
    )
    _log_conversion_summary(summary)
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert R1Arm dual 7-DoF arms + two Dex1 grippers, three-camera JSON v2 MCAP to LeRobot v2.1"
    )
    parser.add_argument(
        "--recover-truncated", action="store_true",
        help="Keep complete messages before unexpected EOF in truncated MCAP files (task may be incomplete)",
    )
    parser.add_argument("--input", type=Path, required=True, help="MCAP file or directory")
    parser.add_argument(
        "--filter-idle-episodes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Filter episodes with only hold/home_reset, both grippers always open and tiny arm action ranges (default)",
    )
    parser.add_argument(
        "--idle-joint-range-threshold",
        type=float,
        default=IDLE_JOINT_RANGE_THRESHOLD,
        help="Maximum whole-episode peak-to-peak arm joint action range for idle filtering, in rad (default: 0.02)",
    )
    parser.add_argument(
        "--idle-gripper-open-tolerance",
        type=float,
        default=IDLE_GRIPPER_OPEN_TOLERANCE,
        help="Tolerance around the Dex1 open action target 0.0245 for idle filtering (default: 0.001)",
    )
    parser.add_argument(
        "--exclude-episodes",
        nargs="+",
        default=[],
        metavar="FILENAME",
        help="Exclude exact MCAP basenames from the input without modifying source files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="New LeRobot dataset root (required unless --validate-only is used)",
    )
    parser.add_argument(
        "--repo-id",
        default="local/r1arm_dual_a7_dex1",
        help="Logical LeRobot repository ID stored with the local dataset",
    )
    parser.add_argument("--task", default=None, help="Override task text for every episode")
    parser.add_argument(
        "--storage",
        choices=("video", "image"),
        default="video",
        help="Store camera streams as MP4 video (default) or individual images",
    )
    parser.add_argument(
        "--vcodec",
        choices=("h264", "hevc", "libsvtav1", "auto"),
        default="h264",
        help="LeRobot video encoder (used only with --storage video)",
    )
    parser.add_argument("--video-backend", default="pyav", choices=("pyav", "torchcodec"))
    parser.add_argument("--image-writer-threads", type=int, default=8)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=50,
        help="pi0.5 action horizon used by the post-conversion loader check (does not change stored actions)",
    )
    parser.add_argument(
        "--skip-post-validation",
        action="store_true",
        help="Skip reloading state, action chunks, and video frames after conversion",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Fully validate every MCAP frame and image without writing a dataset",
    )
    args = parser.parse_args()
    if args.image_writer_threads < 0:
        parser.error("--image-writer-threads must be >= 0")
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    return args


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        args = parse_args()
        convert(args)
    except (ConversionError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        LOGGER.error("Interrupted")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
