"""Exercise portable launch arguments with a fake interpreter, never hardware."""
import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("launcher,mode,port,steps", [
    ("run_single_rtc_robot.sh", "rtc", "8000", "10"),
    ("run_qspi_robot.sh", "async", "8001", "15"),
])
def test_robot_launchers_keep_route_cadence_and_external_settings(tmp_path, launcher, mode, port, steps):
    fake = tmp_path / "fake python"
    fake.write_text('#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    fake.chmod(0o755)
    env = dict(os.environ, ROBOT_PYTHON=str(fake), CHECKPOINT=str(tmp_path / "private step"),
               ASSET_ID="local/example", R1ARM_TELEOP_ROOT=str(tmp_path / "teleop"),
               CALIB_RIGHT=str(tmp_path / "right.txt"), PORT_RIGHT="/dev/example_right",
               HEAD_CAMERA_SPEC="key=head,backend=mock", WRIST_CAMERA="example_wrist")
    env.pop("POLICY_PORT", None)
    result = subprocess.run(["bash", str(ROOT / "deploy_pi05" / launcher)],
                            env=env, check=True, capture_output=True, text=True)
    arguments = json.loads(result.stdout)
    for option, value in [("--chunk-mode", mode), ("--policy-port", port),
                          ("--execute-chunk-steps", steps), ("--checkpoint", env["CHECKPOINT"]),
                          ("--calib", env["CALIB_RIGHT"]), ("--wrist-camera", "example_wrist")]:
        assert arguments[arguments.index(option) + 1] == value
    assert "--no-show" in arguments


def test_missing_checkpoint_stops_before_policy_process(tmp_path):
    env = dict(os.environ)
    env.pop("CHECKPOINT", None)
    result = subprocess.run(["bash", str(ROOT / "deploy_pi05/start_single_rtc_policy.sh")],
                            env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Set CHECKPOINT" in result.stderr
