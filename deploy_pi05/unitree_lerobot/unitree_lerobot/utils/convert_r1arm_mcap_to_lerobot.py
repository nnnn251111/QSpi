#!/usr/bin/env python3
"""Convert R1Arm single-right-arm MCAP recordings directly to LeRobot v3.0.

This converter is intentionally strict.  It targets recordings with:

* ``/episode/meta`` and ``/whole_body/frame`` JSON topics
* R1Arm right arm: J1..J7 plus one Dex1 gripper joint
* two JPEG cameras: head-left and right-wrist
* flat 8-D joint state and flat 8-D absolute joint-position action

Each MCAP file becomes one LeRobot episode.  A directory input is searched
recursively, so a directory containing many ``episode_*.mcap`` files can be
converted in one command.


python unitree_lerobot/utils/convert_r1arm_mcap_to_lerobot.py \
  --input  /home/karthus_chen/mjn/dataset/R1ARM_dataset/pick_blue_cylinder_to_the_plate/2026_10_09_robot_r1arm_right_dex1 \
  --output-dir  /home/karthus_chen/mjn/dataset/R1ARM_dataset/pick_blue_cylinder_to_the_plate/lerobot_v3.0 \
  --repo-id local/r1arm_pick_blue_cylinder_to_plate \
  --task "pick blue cylinder and place it on the plate" \
  --chunk-size 50



"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import math
import shutil
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from mcap.reader import make_reader
from PIL import Image

from lerobot.datasets.lerobot_dataset import (
    CODEBASE_VERSION,
    LeRobotDataset,
    LeRobotDatasetMetadata,
)

LOGGER = logging.getLogger("r1arm_mcap_to_lerobot")

META_TOPIC = "/episode/meta"
FRAME_TOPIC = "/whole_body/frame"
EXPECTED_FORMAT = "r1arm_real_multicamera_mcap_json_v1"
EXPECTED_JOINT_NAMES = (
    "J1",
    "J2",
    "J3",
    "J4",
    "J5",
    "J6",
    "J7",
    "dex1_gripper_joint",
)
CAMERA_FEATURES = {
    "color_0_head_left": "observation.images.head_left",
    "color_3_wrist_right": "observation.images.wrist_right",
}
STATE_KEY = "observation.state"
ACTION_KEY = "action"
STATE_DIM = 8
ACTION_DIM = 8
FPS_WARNING_TOLERANCE = 0.5
FPS_ERROR_TOLERANCE = 1.0


class ConversionError(RuntimeError):
    """Raised when an MCAP violates the expected recording contract."""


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
        raise ConversionError(
            f"{path}: topic {channel.topic!r} uses {channel.message_encoding!r}, expected JSON"
        )
    try:
        value = json.loads(message.data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConversionError(f"{path}: invalid JSON on topic {channel.topic!r}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConversionError(f"{path}: topic {channel.topic!r} payload must be a JSON object")
    return value


def _iter_json_messages(path: Path) -> Iterator[tuple[str, int, dict[str, Any]]]:
    try:
        with path.open("rb") as stream:
            reader = make_reader(stream)
            for _schema, channel, message in reader.iter_messages():
                if channel.topic not in {META_TOPIC, FRAME_TOPIC}:
                    continue
                yield channel.topic, message.log_time, _load_json_message(channel, message, path)
    except ConversionError:
        raise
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
    arm = _require_vector(group, arm_key, 7, context)
    gripper = _require_vector(group, gripper_key, 1, context)
    assembled = np.concatenate((arm, gripper))
    if not np.allclose(full, assembled, rtol=0.0, atol=1e-6):
        raise ConversionError(
            f"{context}: {full_key!r} does not equal {arm_key!r} + {gripper_key!r}"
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


def _read_header(path: Path, task_override: str | None) -> EpisodeHeader:
    meta: dict[str, Any] | None = None
    first_frame: dict[str, Any] | None = None
    meta_count = 0
    for topic, _log_time, payload in _iter_json_messages(path):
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
        raise ConversionError(
            f"{path}: info.format={info.get('format')!r}, expected {EXPECTED_FORMAT!r}"
        )
    expected_config = {
        "robot": "R1Arm",
        "eef": "dex1",
        "dual_arm": False,
        "control_side": "right",
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "camera_count": len(CAMERA_FEATURES),
    }
    for key, expected_value in expected_config.items():
        if config.get(key) != expected_value:
            raise ConversionError(
                f"{path}: config.{key}={config.get(key)!r}, expected {expected_value!r}"
            )

    joint_names = tuple(config.get("joint_names", ()))
    if joint_names != EXPECTED_JOINT_NAMES:
        raise ConversionError(
            f"{path}: joint_names={joint_names!r}, expected {EXPECTED_JOINT_NAMES!r}"
        )
    camera_keys = tuple(config.get("mcap_color_keys", ()))
    if camera_keys != tuple(CAMERA_FEATURES):
        raise ConversionError(
            f"{path}: camera keys/order={camera_keys!r}, expected {tuple(CAMERA_FEATURES)!r}"
        )

    frequency = float(info.get("frequency_hz", math.nan))
    fps = int(round(frequency)) if math.isfinite(frequency) else 0
    if fps <= 0 or not math.isclose(frequency, fps, rel_tol=0.0, abs_tol=0.01):
        raise ConversionError(f"{path}: frequency_hz={frequency!r} is not a supported integer FPS")

    colors = _require_dict(first_frame, "colors", f"{path}: first frame")
    if tuple(colors) != camera_keys:
        raise ConversionError(
            f"{path}: first-frame camera keys/order={tuple(colors)!r}, expected {camera_keys!r}"
        )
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

    task = task_override or str((text or {}).get("goal", "")).strip()
    if not task:
        raise ConversionError(f"{path}: task is empty; pass --task to provide one")
    return EpisodeHeader(path, task, fps, joint_names, camera_keys, image_specs, meta)


def _assert_compatible(reference: EpisodeHeader, candidate: EpisodeHeader) -> None:
    fields = ("fps", "joint_names", "camera_keys", "image_specs")
    for name in fields:
        if getattr(reference, name) != getattr(candidate, name):
            raise ConversionError(
                f"{candidate.path}: {name} differs from first episode {reference.path}"
            )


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

    for topic, log_time, payload in _iter_json_messages(header.path):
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
            raise ConversionError(
                f"{context}: sample_time_ns ({sample_time}) != MCAP log_time ({log_time})"
            )
        if previous_sample_time is not None and sample_time <= previous_sample_time:
            raise ConversionError(f"{context}: sample_time_ns is not strictly increasing")
        if first_sample_time is None:
            first_sample_time = sample_time

        states = _require_dict(payload, "states", context)
        state = _validate_flat_layout(
            states, "joint_state", "arms", "hand_state", f"{context}.states"
        )
        state_alias = _require_vector(states, "robot_q_current", STATE_DIM, f"{context}.states")
        if not np.allclose(state, state_alias, rtol=0.0, atol=1e-6):
            raise ConversionError(f"{context}: joint_state != robot_q_current")

        actions = _require_dict(payload, "actions", context)
        action = _validate_flat_layout(
            actions, "action", "arms", "hand_cmd", f"{context}.actions"
        )
        action_alias = _require_vector(actions, "robot_q_desired", ACTION_DIM, f"{context}.actions")
        if not np.allclose(action, action_alias, rtol=0.0, atol=1e-6):
            raise ConversionError(f"{context}: action != robot_q_desired")

        colors = _require_dict(payload, "colors", context)
        if tuple(colors) != header.camera_keys:
            raise ConversionError(
                f"{context}: camera keys/order={tuple(colors)!r}, expected {header.camera_keys!r}"
            )
        frame: dict[str, Any] = {
            STATE_KEY: state,
            ACTION_KEY: action,
            "task": header.task,
        }
        for raw_key in header.camera_keys:
            image, raw = _decode_image(
                colors.get(raw_key), header.image_specs[raw_key], f"{context}.{raw_key}"
            )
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
        raise ConversionError(
            f"{header.path}: expected one {META_TOPIC} message, found {meta_messages}"
        )
    if frame_count < 2 or first_sample_time is None or previous_sample_time is None:
        raise ConversionError(f"{header.path}: at least two frames are required")

    duration_s = (previous_sample_time - first_sample_time) / 1e9
    measured_fps = (frame_count - 1) / duration_s
    fps_error = abs(measured_fps - header.fps)
    if fps_error > FPS_ERROR_TOLERANCE:
        raise ConversionError(
            f"{header.path}: measured FPS {measured_fps:.3f} differs from metadata FPS {header.fps}"
        )
    if fps_error > FPS_WARNING_TOLERANCE:
        LOGGER.warning(
            "%s: measured FPS %.3f differs from metadata FPS %d; "
            "LeRobot will use the metadata rate",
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
) -> None:
    manifest = {
        "converter": Path(__file__).name,
        "lerobot_codebase_version": CODEBASE_VERSION,
        "repo_id": repo_id,
        "robot_type": "r1arm_a7_dex1_single_right",
        "storage": storage,
        "source_format": EXPECTED_FORMAT,
        "state_key": STATE_KEY,
        "action_key": ACTION_KEY,
        "joint_names": list(EXPECTED_JOINT_NAMES),
        "camera_mapping": CAMERA_FEATURES,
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


def _post_validate(root: Path, repo_id: str, expected_frames: int, chunk_size: int) -> None:
    metadata = LeRobotDatasetMetadata(repo_id=repo_id, root=root)
    required = {STATE_KEY, ACTION_KEY, *CAMERA_FEATURES.values()}
    missing = required.difference(metadata.features)
    if missing:
        raise ConversionError(f"post-validation: missing LeRobot features {sorted(missing)}")
    if metadata.total_frames != expected_frames:
        raise ConversionError(
            f"post-validation: metadata has {metadata.total_frames} frames, expected {expected_frames}"
        )
    if tuple(metadata.features[STATE_KEY]["shape"]) != (STATE_DIM,):
        raise ConversionError("post-validation: observation.state is not 8-D")
    if tuple(metadata.features[ACTION_KEY]["shape"]) != (ACTION_DIM,):
        raise ConversionError("post-validation: action is not 8-D")

    action_times = [i / metadata.fps for i in range(chunk_size)]
    delta_timestamps = {ACTION_KEY: action_times}
    delta_timestamps.update({key: [0.0] for key in CAMERA_FEATURES.values()})
    dataset = LeRobotDataset(
        repo_id=repo_id,
        root=root,
        delta_timestamps=delta_timestamps,
    )
    sample_indices = sorted({0, len(dataset) // 2, len(dataset) - 1})
    for index in sample_indices:
        sample = dataset[index]
        state = np.asarray(sample[STATE_KEY])
        action = np.asarray(sample[ACTION_KEY])
        if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
            raise ConversionError(
                f"post-validation: sample {index} has invalid state shape/value {state.shape}"
            )
        if action.shape != (chunk_size, ACTION_DIM) or not np.isfinite(action).all():
            raise ConversionError(
                f"post-validation: sample {index} has invalid ACT action chunk {action.shape}"
            )
        for feature_key in CAMERA_FEATURES.values():
            image = np.asarray(sample[feature_key])
            if image.shape != (3, 480, 640) or not np.isfinite(image).all():
                raise ConversionError(
                    f"post-validation: sample {index} has invalid {feature_key} shape/value {image.shape}"
                )
    LOGGER.info(
        "ACT compatibility check passed: state=(8,), action chunk=(%d, 8), cameras=2",
        chunk_size,
    )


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


def convert(args: argparse.Namespace) -> Path | None:
    mcap_files = _discover_mcap_files(args.input)
    LOGGER.info("Found %d MCAP episode(s)", len(mcap_files))
    headers = [_read_header(path, args.task) for path in mcap_files]
    reference = headers[0]
    for header in headers[1:]:
        _assert_compatible(reference, header)

    if args.validate_only:
        for episode_index, header in enumerate(headers):
            LOGGER.info("Validating episode %d/%d: %s", episode_index + 1, len(headers), header.path)
            report = _convert_episode(None, header)
            _log_report(report)
        LOGGER.info("Full MCAP validation passed for %d episode(s)", len(headers))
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
    try:
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id,
            root=staging,
            fps=reference.fps,
            robot_type="r1arm_a7_dex1_single_right",
            features=_features(reference, args.storage),
            use_videos=args.storage == "video",
            image_writer_threads=args.image_writer_threads,
            vcodec=args.vcodec,
            video_backend=args.video_backend,
        )
        for episode_index, header in enumerate(headers):
            LOGGER.info("Converting episode %d/%d: %s", episode_index + 1, len(headers), header.path)
            report = _convert_episode(dataset, header)
            reports.append(report)
            _log_report(report)
        dataset.finalize()
        _write_conversion_manifest(staging, args.repo_id, headers, reports, args.storage)
        staging.rename(output_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    if not args.skip_post_validation:
        _post_validate(
            output_dir,
            args.repo_id,
            expected_frames=sum(report.frame_count for report in reports),
            chunk_size=args.chunk_size,
        )
    LOGGER.info("LeRobot v3.0 dataset written to %s", output_dir)
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert R1Arm 7-DoF + Dex1, two-camera MCAP data to LeRobot v3.0"
    )
    parser.add_argument("--input", type=Path, required=True, help="MCAP file or directory")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="New LeRobot dataset root (required unless --validate-only is used)",
    )
    parser.add_argument(
        "--repo-id",
        default="local/r1arm_a7_dex1",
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
        help="ACT chunk length used by the post-conversion loader check",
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
