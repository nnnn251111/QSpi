# Deployment: choose one route

Run each terminal from the repository root and load the same `.env`. Ports below are loopback defaults. The robot can move only through the explicitly started robot client and its hardware confirmation; perception/server terminals do not command motors.

## Route A — current segmented policy

Use a segmented-policy checkpoint and its exact asset ID (`local/qspi_single_distractor_v1` for the example recipe). Its trained selector adapter must exist at the path recorded in `configs/mainline.json`. Changing that path changes the recipe fingerprint; regenerate matching assets when changing the recipe.

Terminal 1, perception:

```bash
bash scripts/mainline.sh frontend --device cuda:0
```

Terminal 2, policy service:

```bash
source .env
bash scripts/mainline.sh serve --checkpoint "$CHECKPOINT" --port 8001 --gpu 0
```

Allocate GPUs appropriately if the perception/policy models cannot coexist on one device. The service checks the frontend and checkpoint fingerprints before serving.

Terminal 3, after preparing the calibrated hardware and gripper service:

```bash
bash deploy_pi05/run_qspi_robot.sh
```

This launcher keeps the existing 15-step async cadence, 30 Hz action timeline, 90 Hz low-level control and headless execution. It logs camera inputs, preprocessing, selected actions and robot feedback. The perception/transport/age/underrun protections remain active. It does not use guided RTC.

## Route B — RGB policy with guided RTC

Set `.env` to an **RGB single-right-arm checkpoint**, its normalization asset ID, and policy port 8000. Do not reuse the segmented checkpoint from Route A.

Terminal 1, policy service:

```bash
bash deploy_pi05/start_single_rtc_policy.sh
```

Terminal 2, after communication and gripper checks:

```bash
bash deploy_pi05/run_single_rtc_robot.sh
```

For matched comparisons, run separately with the same checkpoint, physical settings and scene:

```bash
bash deploy_pi05/run_single_rtc_robot.sh --chunk-mode legacy --log-dir "$PWD/logs/compare_legacy"
bash deploy_pi05/run_single_rtc_robot.sh --chunk-mode async --log-dir "$PWD/logs/compare_async"
bash deploy_pi05/run_single_rtc_robot.sh --chunk-mode rtc --log-dir "$PWD/logs/compare_rtc"
```

Retain each run's raw policy/motor/event logs, not just summary metrics. `r1arm_rtc_report.py` compares compatible run configurations; it rejects mismatched checkpoints/control settings. Optional dashboard code is included, but no UI or preview starts by default.

## Contract and hardware boundary

The examples in `checkpoints/` contain no weights and cannot pass inspection. Supply complete params and normalization assets. Calibrate the actual robot; do not replace missing calibration with zeros or another rig's files. `observe` modes in the underlying clients may still enable/home hardware. No physical deployment was executed while packaging these repositories.
