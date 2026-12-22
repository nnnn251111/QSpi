"""Verify MCAP -> v2.1 interoperability and episode boundaries with the pinned reader."""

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
    path = Path(__file__).with_name("convert_r1arm_mcap_to_lerobot_V2.1.py")
    spec = importlib.util.spec_from_file_location("r1arm_v21_converter", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_mcap(path, episode):
    encoded = io.BytesIO()
    Image.fromarray(np.full((16, 24, 3), 50 + episode, dtype=np.uint8)).save(encoded, format="JPEG")
    image = {
        "height": 16,
        "width": 24,
        "channels": 3,
        "encoding": "jpeg",
        "data": base64.b64encode(encoded.getvalue()).decode(),
    }
    camera_keys = ["color_0_head_left", "color_3_wrist_right"]
    meta = {
        "info": {"format": "r1arm_real_multicamera_mcap_json_v1", "frequency_hz": 30},
        "config": {
            "robot": "R1Arm",
            "eef": "dex1",
            "dual_arm": False,
            "control_side": "right",
            "state_dim": 8,
            "action_dim": 8,
            "camera_count": 2,
            "joint_names": [*[f"J{i}" for i in range(1, 8)], "dex1_gripper_joint"],
            "mcap_color_keys": camera_keys,
        },
        "text": {"goal": f"Move block {episode}"},
    }
    with path.open("wb") as stream:
        writer = Writer(stream)
        writer.start()
        meta_channel = writer.register_channel(topic="/episode/meta", message_encoding="json", schema_id=0)
        frames = writer.register_channel(topic="/whole_body/frame", message_encoding="json", schema_id=0)
        writer.add_message(meta_channel, log_time=0, publish_time=0, data=json.dumps(meta).encode())
        for index in range(4):
            state = [float(episode * 10 + index)] * 7 + [0.01]
            action = [value + 0.1 for value in state[:7]] + [0.02]
            timestamp = 1_000_000_000 + round(index * 1e9 / 30)
            frame = {
                "idx": index,
                "sample_time_ns": timestamp,
                "states": {"joint_state": state, "robot_q_current": state, "arms": state[:7], "hand_state": state[7:]},
                "actions": {"action": action, "robot_q_desired": action, "arms": action[:7], "hand_cmd": action[7:],
                            "q_motor_target": action[:7], "dq_target": [0.] * 7},
                "colors": dict.fromkeys(camera_keys, image),
            }
            writer.add_message(frames, log_time=timestamp, publish_time=timestamp, data=json.dumps(frame).encode())
        writer.finish()


@pytest.mark.parametrize("storage", ["video", "image"])
def test_round_trip_and_episode_end_padding(tmp_path, monkeypatch, converter, storage):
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
            "local/test_r1arm",
            "--storage",
            storage,
            "--no-filter-idle-episodes",
            "--skip-post-validation",
            "--image-writer-threads",
            "0",
        ],
    )
    converter.convert(converter.parse_args())
    dataset = LeRobotDataset("local/test_r1arm", root=output, delta_timestamps={"action": [i / 30 for i in range(50)]})
    assert dataset.meta.info["codebase_version"] == "v2.1"
    assert dataset.meta.total_episodes == 2
    assert (output / "meta/tasks.jsonl").is_file()
    # Last frame of episode 0 must repeat its own final action, never episode 1's action.
    boundary = dataset[3]
    np.testing.assert_allclose(boundary["action"][:, 0], 3.1)
    assert boundary["action"].shape == (50, 8)
    assert boundary["observation.images.head_left"].shape == (3, 16, 24)
    assert dataset[4]["action"][0, 0].item() == pytest.approx(10.1)
    assert dataset.meta.tasks[int(boundary["task_index"])] == "Move block 0"
    assert dataset.meta.tasks[int(dataset[4]["task_index"])] == "Move block 1"


def test_final_motor_labels_and_zero_velocity_contract(converter):
    action = [1.] * 7 + [.02]
    row = dict(action=action, robot_q_desired=action, arms=action[:7], hand_cmd=action[7:],
               q_motor_target=[.5] * 7, dq_target=[0.] * 7, q_purpose=action)
    np.testing.assert_allclose(converter._training_action(row, 'test'), [.5] * 7 + [.02])
    row['dq_target'][0] = .1
    with pytest.raises(converter.ConversionError, match='nonzero dq_target'):
        converter._training_action(row, 'test')
    row['dq_target'][0] = 0.
    row['motor_control_mode'] = 'mit_zero_dq'
    with pytest.raises(converter.ConversionError, match='labels != q_motor_target'):
        converter._training_action(row, 'test')
    row['q_motor_target'] = [float('nan')] * 7
    with pytest.raises(converter.ConversionError, match='NaN or Inf'):
        converter._training_action(row, 'test')
