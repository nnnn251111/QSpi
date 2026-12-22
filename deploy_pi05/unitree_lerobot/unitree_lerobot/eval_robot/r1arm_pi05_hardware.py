"""Feed recorded q_purpose semantics into the user's unchanged dual teleop backend."""
from __future__ import annotations

from dataclasses import replace
import importlib
import hashlib
from pathlib import Path
import sys
import threading
import time
from types import MethodType

import numpy as np


def load_reference(root):
    root = Path(root).expanduser().resolve()
    for name in ('dual', 'robot', 'teleop'):
        module = sys.modules.get(name)
        if module is not None and not Path(module.__file__).resolve().is_relative_to(root):
            raise RuntimeError(f'{name} already loaded from another teleop tree; start a fresh process')
    sys.path.insert(0, str(root))
    vendor = root / 'third_party/unitree_sdk2_python'
    if vendor.is_dir():
        sys.path.insert(0, str(vendor))
    try:
        pair = importlib.import_module('dual.controller')
        config = importlib.import_module('robot.r1arm_config')
        timing = importlib.import_module('teleop.control_timing')
        interval = importlib.import_module('teleop.joint_trajectory').command_interval
    except ImportError as exc:
        raise ImportError('The robot runtime needs the reference teleop dependencies (including '
                          'Pinocchio, SciPy and CycloneDDS); training/check mode needs no hardware runtime') from exc
    return pair, config, timing, interval


class DualArmHardware:
    """One 90 Hz cycle, one target snapshot, original two-bus output barrier.

    Startup/reset delegates to teleop. Normal policy targets bypass IK and the
    q/v/a shaper; the original output limiter, dq and gravity feedforward remain.
    """
    def __init__(self, modules, layouts, options, *, execute, run_log):
        self.options, self.execute, self.run_log = options, execute, run_log
        self.args = options['right']
        self.controller = None
        self._thread = None
        self._stop, self._ready = threading.Event(), threading.Event()
        self._lock = threading.Lock()
        self._target = None
        self._updated = 0.
        self._hold_requested = False
        self._reset_requested = False
        self._context = {}
        self._sample = None
        self._error = None
        self._feedback_recovering = threading.Event()

    def start(self):
        pair, config, timing, interval = load_reference(self.args.teleop_root)
        self._sdk_to_model = pair.sdk_to_model_q
        self._interval, self._clock = interval, timing.PeriodicDeadline(self.args.arm_rate)
        cfg = config.R1ArmConfig(
            trajectory_position_gain=self.args.trajectory_position_gain,
            trajectory_velocity_gain=self.args.trajectory_velocity_gain,
            trajectory_max_speed_rad_s=self.args.max_joint_speed,
            ik_max_acc_per_s2=self.args.trajectory_max_acceleration,
            ik_max_jerk_per_s3=self.args.trajectory_max_jerk,
            reset_blend_frames=self.args.reset_blend_frames,
            dex1_speed=self.args.max_gripper_speed,
        )
        if self.args.urdf:
            cfg = replace(cfg, urdf_path=str(self.args.urdf))
        if self.run_log is not None:
            root = Path(self.args.teleop_root).resolve()
            sources = ['dual/controller.py', 'dual/config.py', 'robot/r1arm_config.py',
                       'robot/r1arm_sdk.py', 'robot/eef/dex1_single.py', 'robot/eef/dex1_endpoints.json',
                       'teleop/r1arm_real_controller.py', 'teleop/r1arm_controller_base.py',
                       'assets/r1arm/R1_Robotic_Arm.urdf', 'assets/r1arm/R1_Robotic_Arm_left.urdf']
            self.run_log.record('events', event='reference_control_source', root=str(root),
                sha256={p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in sources},
                normal_policy_shaper=False, startup_home_shaper=True,
                left_bus_sign=pair.LEFT_BUS_SIGN.tolist())
        try:
            self.controller = pair.R1ArmDualRealController(
                cfg, right_port=self.options['right'].port, left_port=self.options['left'].port,
                right_calibration=self.options['right'].calib, left_calibration=self.options['left'].calib,
                right_home=tuple(self.args.right_home_q), left_home=tuple(self.args.left_home_q),
                recovery_margin=self.args.home_recovery_margin,
                xr_enabled=False, motion_mode=True, mock_xr=False,
                baudrate=self.args.baud, bridge_library=self.args.bridge_lib,
                enable_dex1=True, dex1_interface=self.args.dds_interface, dex1_domain=self.args.dds_domain,
                grip_torque_limit=self.args.grip_torque_limit,
                kp=self.args.kp, kd=self.args.kd, rate=self.args.arm_rate,
                max_joint_speed=self.args.max_joint_speed, max_command_lead=self.args.max_command_lead,
                feedback_timeout=self.args.feedback_timeout, foc_timeout=self.args.foc_timeout,
                home_on_start=not self.args.skip_home,
                gravity_ff=self.args.gravity_ff, tau_clip=self.args.tau_clip,
            )
            for index, arm in enumerate(self.controller.arms.values()):
                factory = arm.bus_factory
                def guarded_factory(library, *, factory=factory):
                    bus = factory(library)
                    send = bus.command_position
                    def guarded_send(*values, **kwargs):
                        try:
                            return send(*values, **kwargs)
                        except RuntimeError as exc:
                            if 'command cycle missing fresh feedback' in str(exc):
                                self._feedback_recovering.set()
                            raise
                    bus.command_position = guarded_send
                    return bus
                arm.bus_factory = guarded_factory
                original = arm.prepare_step
                def prepare(current, dt, *, original=original, index=index):
                    if current._reset_blending or current._recovery_active:
                        return original(dt)
                    return self._prepare_policy(current, index, dt)
                arm.prepare_step = MethodType(prepare, arm)
            self.controller.start()
            self._target = self._issued_target()
            self._thread = threading.Thread(target=self._loop, name='r1arm-pi05-pair', daemon=True)
            self._thread.start()
            if not self._ready.wait(self.args.home_timeout):
                raise TimeoutError('Reference home did not finish before --home-timeout')
            self._raise_error()
        except BaseException:
            self.close()
            raise

    def _issued_target(self):
        values = []
        for arm in self.controller.arms.values():
            values.extend(self._sdk_to_model(arm.command_sdk))
            values.append(arm.grippers[arm.control_side].current)
        return np.asarray(values)

    def _prepare_policy(self, arm, index, dt):
        action = (self._cycle_target.reshape(2, 8)[index] if self._ready.is_set() else
                  np.r_[self._sdk_to_model(arm.command_sdk), arm.grippers[arm.control_side].current])
        side = arm.control_side
        q_reference = arm.q.copy()
        q_target = q_reference.copy()
        q_target[arm.arm_q_indices] = np.clip(action[:7], arm.model_lower, arm.model_upper)
        if self.args.shape_policy_actions:
            # Optional experiment: demonstrations store q_purpose after this
            # shaper, so enabling this intentionally smooths the predicted
            # q_purpose a second time before the low-level command limiter.
            q_shaped = arm._trajectory_step(side, q_reference, q_target, dt)
            arm.q[arm.arm_q_indices] = q_shaped[arm.arm_q_indices]
            arm._last_ik_solver[side] = 'policy_q_purpose_trajectory_shaper'
        else:
            # q_purpose is already shaped in the demonstrations; direct is the
            # default. The separate low-level slew/lead limits remain active.
            arm.q[arm.arm_q_indices] = q_target[arm.arm_q_indices]
            arm._trajectory_q_cmd[side] = arm.arm_q().copy()
            arm._trajectory_v_cmd[side] = (arm.arm_q() - q_reference[arm.arm_q_indices]) / dt
            arm._trajectory_a_cmd[side] = np.zeros(7)
            arm._last_ik_solver[side] = 'policy_q_purpose_direct'
        arm.active = False  # No XR tracking/trigger state machine during policy execution.
        gripper = arm.grippers[side]
        trigger = np.clip((gripper.open_q - action[7]) / (gripper.open_q - gripper.close_q), 0., 1.)
        value = gripper.update(trigger, dt)  # Same rate limiter, using real 90 Hz elapsed time.
        arm.q[arm.dex1_q_indices] = value
        arm._send_dex1_all()
        return arm.q

    def _loop(self):
        period, last = 1. / self.args.arm_rate, None
        try:
            clock = type(self._clock)(self.args.arm_rate)
            while not self._stop.is_set():
                now = time.monotonic()
                dt = self._interval(period if last is None else now - last)
                last = now
                with self._lock:
                    if self._reset_requested:
                        self.controller.reset()
                        self._reset_requested = False
                        self._ready.clear()
                        self._updated = 0.
                        self._context = {}
                    stale = self._updated and now - self._updated > self.args.action_timeout
                    if self._hold_requested or stale:
                        self._target = self._issued_target()
                        self._updated, self._hold_requested = 0., False
                        self._context = {}
                    self._cycle_target = self._target.copy()
                    context = dict(self._context)
                samples = self.controller.step(dt, sample_inputs=False,
                                               cycle_time_monotonic_ns=round(now * 1e9))
                with self._lock:
                    self._sample = samples
                    if not self._ready.is_set() and not any(
                            arm._reset_blending or arm._recovery_active for arm in self.controller.arms.values()):
                        self._target = self._issued_target()
                        self._ready.set()
                if self.run_log is not None:
                    for side, sample in samples.items():
                        control_path = ('reference_teleop_policy_shaper'
                                        if self.args.shape_policy_actions
                                        else 'reference_teleop_direct')
                        self.run_log.record('control', arm_side=side, controller=control_path,
                                            **context, **sample)
                clock.wait()
        except BaseException as exc:
            self._error = exc
            self._ready.set()
            self._stop.set()
            self.controller.stop()

    def _raise_error(self):
        if self._error is not None:
            raise RuntimeError('Reference dual-arm control failed') from self._error
        if self._feedback_recovering.is_set():
            raise RuntimeError('Reference feedback recovery entered: discard policy queue and restart from fresh observations')

    def observation(self):
        self._raise_error()
        with self._lock:
            if self._sample is None:
                raise RuntimeError('No complete dual-arm control snapshot')
            result = []
            for side in ('right', 'left'):
                arm = self.controller.arms[side]
                record = arm.hand_ctrl.get_record_data()
                if not record.get('feedback_valid', False):
                    raise RuntimeError(f'{side} Dex1 feedback missing/stale')
                ratio = float(record['hand_state'][0])
                if not np.isfinite(ratio):
                    raise RuntimeError(f'{side} Dex1 feedback nonfinite')
                cfg = arm.config
                result.extend(self._sample[side]['q_measured'])
                result.append(cfg.dex1_close + np.clip(ratio, 0., 1.) * (cfg.dex1_open - cfg.dex1_close))
        return np.asarray(result)

    @property
    def _last_gripper_target(self):
        return [arm.grippers[side].current for side, arm in self.controller.arms.items()]

    def set_policy_target(self, action, **context):
        self._raise_error()
        action = np.asarray(action, dtype=float)
        if action.shape != (16,) or not np.isfinite(action).all():
            raise ValueError('Expected finite right-first 16-D q_purpose')
        if self.execute:
            with self._lock:
                if not self._ready.is_set() or self._reset_requested:
                    raise RuntimeError('Reference home is in progress; wait for measured settling')
                self._target = action.copy()
                self._updated = time.monotonic()
                self._context = context
                self._hold_requested = False

    def hold(self):
        self._raise_error()
        with self._lock:
            self._hold_requested = True

    def reset_home(self):
        self._raise_error()
        with self._lock:
            self._reset_requested = True

    def close(self):
        self._stop.set()
        if self.controller is not None:
            for arm in self.controller.arms.values():
                arm._feedback_hold_stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.)
            if self._thread.is_alive():
                raise RuntimeError('Control worker did not exit; refusing to close a bus during native IO')
            self._thread = None
        if self.controller is not None:
            self.controller.stop()
            self.controller = None
