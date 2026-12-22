import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from qspi.run import model_ready, preflight


class LifecycleTests(unittest.TestCase):
    def test_incomplete_download_is_not_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}")
            (root / "first.safetensors").write_bytes(b"x" * 2048)
            self.assertFalse(model_ready(root))
            (root / "download_complete.json").write_text(json.dumps({"weight_shards": ["missing.safetensors"]}))
            self.assertFalse(model_ready(root))

    def test_missing_sam_does_not_launch_any_model(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("qspi.run.model_ready", side_effect=[True, False]), patch("qspi.run.subprocess.run") as run:
                with self.assertRaises(FileNotFoundError):
                    preflight(SimpleNamespace(observation=Path("not_needed.npz")), Path(directory) / "out")
                run.assert_not_called()

    def test_qwen_failure_prevents_sam_and_policy_launch(self):
        obs = {"state": np.zeros(16, np.float32),
               "images": {key: np.zeros((32, 32, 3), np.uint8) for key in ("head_left", "wrist_left", "wrist_right")}}
        with tempfile.TemporaryDirectory() as directory:
            with patch("qspi.run.model_ready", return_value=True), patch("qspi.run.load_observation", return_value=obs), \
                    patch("qspi.run.subprocess.run", side_effect=subprocess.CalledProcessError(1, "qwen")) as run:
                with self.assertRaises(subprocess.CalledProcessError):
                    preflight(SimpleNamespace(observation=Path("test.npz"), instruction="抓红苹果"), Path(directory) / "out")
                self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
