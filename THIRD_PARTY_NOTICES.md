# Third-party sources

- `deploy_pi05/openpi-RLT` is the compatible local OpenPI-derived policy snapshot, including R1Arm/RTC changes. Its Apache-2.0 and Gemma notices are retained in that directory.
- `deploy_pi05/vendor/lerobot_v21` contains the compatible LeRobot v2.1 loader. Its original license is retained.
- `deploy_pi05/unitree_lerobot` contains the selected R1Arm robot runtime and its original license.
- SAM3 and Qwen3-VL are external models used through installed libraries; their source/model terms remain independent of this project's license.
- Guided RTC follows the published [Physical Intelligence reference](https://github.com/Physical-Intelligence/real-time-chunking-kinetix). No new RTC algorithm or model architecture is claimed.
- SDKs/calibration are supplied externally through [R1-7A](https://github.com/unitreerobotics/R1-7A).

Source inventory and publication hashes are in `SOURCE_MANIFEST.json`. No datasets, trained adapters, policy weights or Python environments are redistributed.
