"""Check dual-arm layout, all cameras, idle filtering and LeRobot episode boundaries."""
# ruff: noqa: SLF001 -- Exercise the standalone converter's validation helpers.

import base64
import importlib.util
import io
import json
from pathlib import Path
import sys

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from mcap.writer import Writer
import numpy as np
from PIL import Image
import pytest


@pytest.fixture(scope="module")
def converter():
    path = Path(__file__).with_name("convert_r1arm_dual_mcap_to_lerobot_V2.1.py")
    spec = importlib.util.spec_from_file_location("r1arm_dual_v21_converter", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_mcap(path, episode=0, *, mutate=None, idle=False):
    colors = {}
    for camera, value in zip(
        ("color_0_head_left", "color_2_wrist_left", "color_3_wrist_right"), (40, 100, 180), strict=True
    ):
        encoded = io.BytesIO()
        Image.fromarray(np.full((16, 24, 3), value, dtype=np.uint8)).save(encoded, format="JPEG")
        colors[camera] = {
            "height": 16,
            "width": 24,
            "channels": 3,
            "encoding": "jpeg",
            "data": base64.b64encode(encoded.getvalue()).decode(),
        }
    meta = {
        "info": {"format": "r1arm_dual_real_mcap_json_v2", "frequency_hz": 30, "camera_order": list(colors)},
        "config": {
            "dual_arm": True,
            "state_dim": 16,
            "action_dim": 16,
            "joint_names": [
                *[f"J{i}" for i in range(1, 8)],
                "dex1_gripper_joint",
                *[f"left_J{i}" for i in range(1, 8)],
                "left_dex1_gripper_joint",
            ],
        },
        "text": {"goal": f"Insert tube {episode}"},
    }
    frames = []
    for index in range(4):
        q = float(episode * 10 + index) if not idle else 0.0
        state = [q] * 7 + [0.01] + [q + 2] * 7 + [0.02]
        action = [q + 0.1] * 7 + [0.0245] + [q + 2.1] * 7 + [0.0245]
        frames.append(
            {
                "idx": index,
                "sample_time_ns": 1_000_000_000 + round(index * 1e9 / 30),
                "states": {
                    "joint_state": state,
                    "robot_q_current": state,
                    "arms": state[:7] + state[8:15],
                    "hand_state": [state[7], state[15]],
                },
                "actions": {
                    "action": action,
                    "robot_q_desired": action,
                    "arms": action[:7] + action[8:15],
                    "hand_cmd": [action[7], action[15]],
                    "control_mode": "hold",
                },
                "colors": colors.copy(),
            }
        )
    if mutate is not None:
        mutate(meta, frames)
    with path.open("wb") as stream:
        writer = Writer(stream)
        writer.start()
        meta_channel = writer.register_channel(topic="/episode/meta", message_encoding="json", schema_id=0)
        channel = writer.register_channel(topic="/whole_body/frame", message_encoding="json", schema_id=0)
        # Real recordings contain a separate high-rate controller channel.
        control = writer.register_channel(topic="/r1arm/control_sample", message_encoding="json", schema_id=0)
        writer.add_message(meta_channel, log_time=0, publish_time=0, data=json.dumps(meta).encode())
        for frame in frames:
            timestamp = frame["sample_time_ns"]
            writer.add_message(control, log_time=timestamp, publish_time=timestamp, data=b'{"extra": true}')
            writer.add_message(channel, log_time=timestamp, publish_time=timestamp, data=json.dumps(frame).encode())
        writer.finish()


@pytest.mark.parametrize("storage", ["video", "image"])
def test_round_trip_three_cameras_and_episode_boundary(tmp_path, monkeypatch, converter, storage):
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    for episode in range(2):
        _write_mcap(recordings / f"episode_{episode}.mcap", episode)
    output = tmp_path / "lerobot_v21"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert",
            "--input",
            str(recordings),
            "--output-dir",
            str(output),
            "--repo-id",
            "local/test_r1arm_dual",
            "--storage",
            storage,
            "--image-writer-threads",
            "0",
        ],
    )
    # Run the default post-validation too, without the single-arm training config.
    converter.convert(converter.parse_args())
    dataset = LeRobotDataset(
        "local/test_r1arm_dual",
        root=output,
        video_backend="pyav",
        delta_timestamps={"action": [i / 30 for i in range(50)]},
    )
    assert dataset.meta.info["codebase_version"] == "v2.1"
    assert dataset.meta.total_episodes == 2
    assert dataset.meta.total_frames == 8
    boundary = dataset[3]
    assert boundary["action"].shape == (50, 16)
    np.testing.assert_allclose(boundary["action"][:, :7], 3.1)
    np.testing.assert_allclose(boundary["action"][:, 8:15], 5.1)
    np.testing.assert_allclose(boundary["action"][:, [7, 15]], 0.0245)
    np.testing.assert_allclose(boundary["observation.state"], [3.0] * 7 + [0.01] + [5.0] * 7 + [0.02])
    for camera, value in (("head_left", 40), ("wrist_left", 100), ("wrist_right", 180)):
        image = boundary[f"observation.images.{camera}"]
        assert image.shape == (3, 16, 24)
        assert image.mean().item() * 255 == pytest.approx(value, abs=2)
    assert dataset[4]["action"][0, 0].item() == pytest.approx(10.1)
    assert dataset.meta.tasks[int(boundary["task_index"])] == "Insert tube 0"
    assert dataset.meta.tasks[int(dataset[4]["task_index"])] == "Insert tube 1"
    manifest = json.loads((output / "meta/mcap_conversion.json").read_text())
    assert manifest["openpi_delta_joint_mask"] == [True] * 7 + [False] + [True] * 7 + [False]
    assert len(manifest["camera_mapping"]) == 3


@pytest.mark.parametrize("change", ["none", "left_arm", "right_gripper", "left_gripper", "unknown_mode"])
def test_idle_filter_checks_both_arms_and_both_grippers(tmp_path, converter, change):
    def mutate(_meta, frames):
        action = frames[-1]["actions"]
        if change == "left_arm":
            action["arms"][7] += 0.1
            action["action"][8] += 0.1
        elif change in {"right_gripper", "left_gripper"}:
            grip = 0 if change == "right_gripper" else 1
            action["hand_cmd"][grip] = 0.01
            action["action"][[7, 15][grip]] = 0.01
        elif change == "unknown_mode":
            for frame in frames:
                frame["actions"].pop("control_mode")

    path = tmp_path / "idle.mcap"
    _write_mcap(path, idle=True, mutate=mutate)
    inspection = converter._inspect_idle_episode(path, 0.02, 0.001)
    assert inspection["filtered"] is (change == "none")


@pytest.mark.parametrize(
    ("change", "match"),
    [("wrong_layout", "does not match"), ("missing_camera", "camera keys"), ("bad_alias", "action !=")],
)
def test_reject_inconsistent_recordings(tmp_path, converter, change, match):
    def mutate(_meta, frames):
        frame = frames[-1]
        if change == "wrong_layout":
            action = frame["actions"]
            action["action"] = action["arms"] + action["hand_cmd"]
            action["robot_q_desired"] = action["action"]
        elif change == "missing_camera":
            frame["colors"].pop("color_2_wrist_left")
        else:
            frame["actions"]["robot_q_desired"] = [0.0] * 16

    path = tmp_path / "bad.mcap"
    _write_mcap(path, mutate=mutate)
    header = converter._read_header(path, None)
    with pytest.raises(converter.ConversionError, match=match):
        converter._convert_episode(None, header)


def test_empty_task_requires_override(tmp_path, converter):
    path = tmp_path / "empty_goal.mcap"
    _write_mcap(path, mutate=lambda meta, _frames: meta["text"].update(goal=""))
    with pytest.raises(converter.ConversionError, match="--task"):
        converter._read_header(path, None)
    assert converter._read_header(path, "insert the tube").task == "insert the tube"


def test_truncated_mcap_requires_explicit_recovery(tmp_path, converter):
    path = tmp_path / "truncated.mcap"
    _write_mcap(path)
    expected = list(converter._iter_json_messages(path))
    # Remove the footer and trailing magic, leaving complete message chunks.
    path.write_bytes(path.read_bytes()[:-37])
    with pytest.raises(converter.ConversionError, match="truncated MCAP"):
        list(converter._iter_json_messages(path))
    assert list(converter._iter_json_messages(path, recover_truncated=True)) == expected


def test_recovery_does_not_hide_invalid_magic(tmp_path, converter):
    path = tmp_path / "invalid.mcap"
    path.write_bytes(b"not mcap" + b"\0" * 32)
    with pytest.raises(converter.ConversionError, match="invalid magic"):
        list(converter._iter_json_messages(path, recover_truncated=True))
