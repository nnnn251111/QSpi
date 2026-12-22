# Getting started

Run from the QSpi root. Install [uv](https://docs.astral.sh/uv/) and system FFmpeg. Use isolated perception, policy and robot environments; do not install Transformers 5 into the existing JAX policy environment.

## Perception

```bash
bash scripts/bootstrap.sh
cp .env.example .env
```

The bootstrap script creates `.venv-perception` with `requirements-perception.txt` and refuses to overwrite an existing environment. Obtain official SAM3/Qwen assets and your trained selector adapter as described in [Models](../models/README.md).

## Policy

```bash
UV_PROJECT_ENVIRONMENT="$PWD/deploy_pi05/envs/policy" \
  uv sync --project deploy_pi05/openpi-RLT --python 3.11
```

The bundled source is the working local policy snapshot, including the R1Arm/RTC changes. Dependencies still require a network-resolvable upstream setup. Installation is not certified solely by including source/lock files.

## Robot

Prepare [R1-7A](https://github.com/unitreerobotics/R1-7A), its SDK bridge, serial/DDS, Pinocchio/Placo and camera dependencies in an isolated robot environment. Add the OpenPI client and WebSocket runtime there:

```bash
python -m pip install -e deploy_pi05/openpi-RLT/packages/openpi-client 'websockets>=14' opencv-python
```

Edit `.env`: interpreter paths, complete checkpoint and asset ID, R1-7A root, actual arm/gripper serial ports, per-arm calibration and head/wrist camera devices. The environment setup does not activate motors. No calibration values or private weights are shipped.

## Check before execution

Use the project tests and the server `--inspect` mode with your complete checkpoint. Run R1-7A communication/camera checks and prepare the gripper service before any robot client. Use [Deployment](DEPLOYMENT.md) to choose the RGB RTC or segmented route deliberately.
