"""Hardware CLI options shared by live and dataset Pi0.5 entry points.

This module only defines arguments; importing it does not load hardware.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[3]
REFERENCE = Path(os.environ.get('R1ARM_TELEOP_ROOT', str(WORKSPACE / 'R1-7A')))


def add_hardware_arguments(parser):
    parser.add_argument('--log-every', type=int, default=5)
    parser.add_argument('--log-dir', type=Path, default=WORKSPACE / 'unitree_lerobot/logs/r1arm_pi05')
    parser.add_argument('--no-save-log', action='store_true')
    parser.add_argument('--rerun', action='store_true')
    parser.add_argument('--rerun-save', action='store_true')
    parser.add_argument('--auto-start', action='store_true')
    parser.add_argument('--sdk-root', type=Path, default=Path(os.environ.get('R1ARM_SDK_ROOT', REFERENCE.parent / 'R1_arm_SDK_x86/r1_arm')))
    parser.add_argument('--bridge-lib', type=Path)
    parser.add_argument('--calib', type=Path)
    parser.add_argument('--port', default='')
    for side in ('right', 'left'):
        parser.add_argument(f'--{side}-port')
        parser.add_argument(f'--{side}-calib', type=Path)
    parser.add_argument('--teleop-root', type=Path, default=REFERENCE)
    parser.add_argument('--left-j3-convention', choices=('sdk', 'mirrored'), default='mirrored',
                        help='Reference v5 uses mirrored J3 bus sign and the left URDF')
    for joint, choices, default in (('j2', ('mirrored', 'sdk'), 'mirrored'),
                                     ('j4', ('model', 'sdk'), 'model'),
                                     ('j6', ('mirrored', 'sdk'), 'mirrored')):
        parser.add_argument(f'--left-{joint}-convention', choices=choices, default=default)
    parser.add_argument('--left-j7-turns', type=int, choices=(0, 1), default=0,
                        help='Dual-arm left J7 feedback turn correction; current calibration uses 0 turns.')
    parser.add_argument('--baud', type=int, default=6_000_000)
    parser.add_argument('--dds-interface', default='lo')
    parser.add_argument('--dds-domain', type=int, default=0)
    parser.add_argument('--dex1-side', choices=('left', 'right'), default='right')
    parser.add_argument('--grip-torque-limit', type=float, default=-1.)
    parser.add_argument('--gravity-ff', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        '--shape-policy-actions', action='store_true',
        help=('Pass policy q targets through the reference q/v/a trajectory shaper. '
              'Default is direct policy targets, matching the existing deployment path.'),
    )
    parser.add_argument('--urdf', type=Path)
    parser.add_argument('--skip-home', action='store_true', help='Skip reference-controller home on startup')
    parser.add_argument('--reset-blend-frames', type=int, default=60)
    parser.add_argument('--home-recovery-margin', type=float, default=.25)
    parser.add_argument('--max-action-age', type=float, default=1.,
                        help='Reject policy responses/actions older than this observation age in seconds')
    parser.add_argument('--right-home-q', type=lambda s: np_home(s), default=(0.,.5,0.,-.5,0.,0.,0.))
    parser.add_argument('--left-home-q', type=lambda s: np_home(s), default=(0.,.2,0.,-.2,0.,0.,0.))
    parser.add_argument('--no-confirm', action='store_true')
    for name, default in (
        ('frequency', 30.), ('arm-rate', 90.), ('kp', 60.), ('kd', 10.),
        ('max-joint-speed', 1.), ('max-command-lead', .15), ('max-gripper-speed', .08),
        ('trajectory-position-gain', 64.), ('trajectory-velocity-gain', 16.),
        ('trajectory-max-acceleration', 6.), ('trajectory-max-jerk', 80.), ('tau-clip', 12.3),
        ('action-timeout', .5), ('feedback-timeout', 3.), ('foc-timeout', 1.),
        ('home-joint-speed', 1.), ('home-timeout', 60.), ('home-tolerance', .05), ('home-velocity-tolerance', .05),
        ('camera-fps', 30.), ('camera-wait', 5.), ('max-image-age', .5), ('max-camera-skew', .1),
        ('state-arm-margin', .1), ('state-gripper-margin', .005),
    ):
        parser.add_argument('--' + name, type=float, default=default)
    parser.add_argument('--head-camera', default='/dev/v4l/by-id/usb-SN0002_1080P_USB_Camera_46435000_P030C00_SN0002-video-index0')
    parser.add_argument('--wrist-camera', default='JR0002')
    parser.add_argument('--left-wrist-camera', default='JR0001')
    parser.add_argument('--right-wrist-camera', default='JR0002')
    parser.add_argument('--camera-fourcc', default='')
    parser.add_argument('--head-fourcc')
    parser.add_argument('--wrist-fourcc', default='MJPG')
    parser.add_argument('--left-wrist-fourcc')
    parser.add_argument('--right-wrist-fourcc')
    parser.add_argument('--camera-width', type=int, default=640)
    parser.add_argument('--camera-height', type=int, default=480)
    parser.add_argument('--allow-swapped-cameras', action='store_true')
    for prefix in ('head', 'wrist', 'left-wrist', 'right-wrist'):
        parser.add_argument(f'--{prefix}-rotate', type=int, choices=(0, 90, 180, 270), default=0)
        parser.add_argument(f'--{prefix}-flip-horizontal', action='store_true')
        parser.add_argument(f'--{prefix}-flip-vertical', action='store_true')
    parser.add_argument('--show', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--show-gui', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--preview-path', type=Path, default=Path('/tmp/r1arm_pi05_preview.jpg'))
    parser.add_argument('--preview-host', default='127.0.0.1')
    parser.add_argument('--preview-port', type=int, default=8765)


def np_home(text):
    import numpy as np
    try:
        result = tuple(float(v) for v in text.split(','))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('home must be seven finite model angles') from exc
    if len(result) != 7 or not np.isfinite(result).all():
        raise argparse.ArgumentTypeError('home must be seven finite model angles')
    return result
