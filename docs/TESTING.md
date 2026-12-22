# Testing without hardware

Use the perception/test Python environment with NumPy, Pillow, PyTorch, OpenCV, PyArrow, MCAP, Matplotlib and pytest. From the repository root:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src:scripts:deploy_pi05/unitree_lerobot:deploy_pi05/openpi-RLT/packages/openpi-client/src \
  python -m pytest tests deploy_pi05/unitree_lerobot/unitree_lerobot/eval_robot/test -q
```

Tests use fake hardware, synthetic observations and local mock services. Two dataset-reader tests require an external compatible modern LeRobot package; four reference-controller tests require R1ARM_TELEOP_ROOT pointing to the separately installed reference. Missing dependencies are reported as skips. These checks do not load private models or prove physical-robot stability.
