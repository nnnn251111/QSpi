# Current local architecture

The publication follows the local implementation at preparation time, rather than the early Qwen2.5-VL startup-only scene check.

## Segmented single-right-arm policy

1. SAM3 proposes `apple` and `black plate` instances.
2. Fine-tuned Qwen3-VL-4B selects candidate IDs from the current first frame.
3. Frozen SAM3 tracks the selected target/destination forward, with visibility and unique-reassociation checks.
4. `qspi.frontend.paint` preserves foreground RGB exactly and multiplies the remaining head background by 0.1. The wrist view is unchanged.
5. π0.5 consumes the enhanced head, original right wrist, measured 8-D state and task text, returning 50 × 8 absolute actions.

The selector adapter is required but not distributed. Downloading Qwen base alone does not reproduce the fine-tuned selection behavior. The recipe fingerprint includes perception/adapter settings; edited settings require matching regenerated training assets and checkpoint contracts.

Observations are sampled every 15 source frames (2 Hz); actions remain on a 30 Hz timeline and the robot controller runs at 90 Hz. Train and deploy preprocessing share the same implementation. Terminal/future-frame teacher information is only for offline supervision; deployed first-frame selection does not use future observations.

Frontend initialization produces an acknowledgment, not an action chunk. A fresh observation is taken afterward. Identity loss or invalid/mismatched contracts reject inference.

## RGB execution comparison

`start_single_rtc_policy.sh` and `run_single_rtc_robot.sh` serve/execute an RGB checkpoint with legacy, async or guided RTC modes. The existing RGB launcher replans every 10 action steps, starting with delay 5 and prefix horizon 20. Delayed, expired or underrun actions remain fail-stop conditions.

## Do not combine recipes implicitly

`run_qspi_robot.sh` uses the segmented policy's async path, replanning every 15 steps, with its own recording contract. The segmented wrapper has not been validated as a guided RTC service. A combined route is future work; enabling the RGB launcher against a segmented checkpoint is not an established deployment procedure.

## Source layout

```text
src/qspi/                         perception, preparation, training and service logic
scripts/mainline.sh               primary segmented-policy entry
scripts/*selector*                selector training and split checks
configs/mainline.json             shared perception/training recipe
deploy_pi05/openpi-RLT/           compatible customized policy source
deploy_pi05/vendor/lerobot_v21/   required data loader source
deploy_pi05/unitree_lerobot/      robot client, contract, RTC and diagnostics
```

Machine environments, SDKs, calibration, datasets, weights and run outputs are external/local assets. Earlier operational notes are historical context, not current default commands.
